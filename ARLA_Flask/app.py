"""Serveur Flask local. Le moteur d'apprentissage tourne dans un processus séparé."""
import os
import re
import sys
import secrets
import subprocess
import threading
import importlib.util
from pathlib import Path
from uuid import uuid4
from datetime import datetime
import numpy as np
import pandas as pd
from flask import (Flask, render_template, request, redirect, url_for, flash,
                   abort, jsonify, send_from_directory, session)
from data_service import (MAX_BYTES, id_valide, lire_json, ecrire_json,
    enregistrer_dataset, charger_dataset, tableaux_numeriques, selection_variables, analyse_qualite)
from model_service import ModeleInference, evaluer

BASE = Path(__file__).resolve().parent
DATA, MODELS, JOBS, EXPORTS = [BASE / n for n in ("donnees", "modeles", "resultats", "exports")]
for d in (DATA, MODELS, JOBS, EXPORTS):
    d.mkdir(exist_ok=True)

app = Flask(__name__)
app.config.update(SECRET_KEY=secrets.token_hex(32), MAX_CONTENT_LENGTH=MAX_BYTES+1024*1024,
                  SESSION_COOKIE_SAMESITE="Strict", SESSION_COOKIE_HTTPONLY=True)
LOCK = threading.Lock()
PROCESSUS = {}
REPORTS = {"historique.csv", "diagnostic.csv", "performances.csv", "predictions.csv", "journal.log"}
MODEL_RE = re.compile(r"arla_(reference|[a-f0-9]{32})\.pt")

@app.context_processor
def contexte():
    if "csrf" not in session:
        session["csrf"] = secrets.token_urlsafe(32)
    return {"csrf": session["csrf"]}

@app.before_request
def protection_formulaires():
    if request.method == "POST":
        if not secrets.compare_digest(session.get("csrf",""), request.form.get("csrf","")) or not session.get("csrf"):
            abort(400, "Formulaire expiré. Rechargez la page.")

@app.errorhandler(413)
def trop_grand(exc):
    flash("Fichier trop volumineux (maximum 160 Mio).", "error")
    return redirect(url_for("donnees"))

@app.template_filter("nombre")
def nombre(v):
    if v is None: return "—"
    if isinstance(v, (float, np.floating)):
        return f"{v:.4f}"
    return str(v)

def jeux():
    liste=[]
    for p in DATA.glob("*.json"):
        try:
            id_valide(p.stem)
            if p.with_suffix(".csv").is_file(): liste.append(lire_json(p))
        except (ValueError, OSError): continue
    return sorted(liste,key=lambda d:d["nom"])

def modeles():
    liste=[]
    for p in sorted(MODELS.glob("*.pt")):
        if not MODEL_RE.fullmatch(p.name): continue
        meta=p.with_suffix(".json")
        try: m=lire_json(meta) if meta.exists() else {}
        except (OSError, ValueError): m={}
        liste.append({**m,"nom":p.name,"seuil":m.get("seuil",.5)})
    return liste

def etat_travail(identifiant):
    id_valide(identifiant)
    dossier=JOBS/identifiant
    p=dossier/"statut.json"
    if not p.is_file(): raise ValueError("Travail introuvable.")
    etat=lire_json(p)
    processus=PROCESSUS.get(identifiant)
    if processus is not None and processus.poll() is not None and etat["etat"] in ("en_attente","en_cours"):
        etat.update(etat="erreur",message="Processus interrompu. Consultez le journal.")
        ecrire_json(p,etat)
    return etat

def travaux():
    liste=[]
    for p in JOBS.iterdir():
        if not p.is_dir(): continue
        try: liste.append(etat_travail(p.name))
        except (ValueError,OSError): continue
    return sorted(liste,key=lambda d:d.get("date",""),reverse=True)

def chemin_modele(nom):
    if not MODEL_RE.fullmatch(nom) or not (MODELS/nom).is_file():
        raise ValueError("Modèle local introuvable.")
    return MODELS/nom

def entier(nom,defaut,mini,maxi):
    v=int(request.form.get(nom,defaut))
    if not mini<=v<=maxi: raise ValueError(f"{nom} : valeur entre {mini} et {maxi}.")
    return v

def safe_csv_label(v):
    # Empêcher l'interprétation de libellés comme des formules dans un tableur.
    return "'"+v if isinstance(v,str) and v[:1] in ("=","+","-","@","\t","\r") else v

@app.get("/")
def index():
    return render_template("index.html",jeux=jeux(),modeles=modeles(),travaux=travaux())

@app.route("/donnees",methods=["GET","POST"])
def donnees():
    if request.method=="POST":
        try:
            f=request.files.get("fichier")
            if not f or not f.filename.lower().endswith(".csv"):
                raise ValueError("Sélectionnez un fichier CSV.")
            meta=enregistrer_dataset(DATA,f.filename,f.read(MAX_BYTES+1))
            flash(f"Importation réussie : {meta['lignes']} observations.", "success")
        except (ValueError,OSError,pd.errors.ParserError) as e: flash(str(e),"error")
        return redirect(url_for("donnees"))
    return render_template("donnees.html",jeux=jeux())

@app.route("/qualite",methods=["GET","POST"])
def qualite():
    resultat=None
    if request.method=="POST":
        try:
            df=charger_dataset(DATA,request.form["dataset"])
            X=tableaux_numeriques(df,selection_variables(df,request.form.get("cible","").strip(),request.form.get("exclure","")))
            v,l=analyse_qualite(X)
            identifiant=uuid4().hex
            fichiers=[f"qualite_{identifiant}_variables.csv",f"qualite_{identifiant}_observations.csv"]
            v.assign(Variable=v.Variable.map(safe_csv_label)).to_csv(EXPORTS/fichiers[0],index=False,encoding="utf-8-sig")
            l.to_csv(EXPORTS/fichiers[1],index=False,encoding="utf-8-sig")
            resultat=dict(lignes=len(X),variables=X.shape[1],manquantes=int(X.isna().sum().sum()),
                taux=float(X.isna().to_numpy().mean()*100),atypicite=float(l.Atypicite_effective_uniforme.mean()),
                couverture=float(l.Couverture.mean()*100),table=v.head(25).fillna("—").to_dict("records"),fichiers=fichiers)
        except (ValueError,OSError,KeyError) as e: flash(str(e),"error")
    return render_template("qualite.html",jeux=jeux(),resultat=resultat)

@app.route("/entrainement",methods=["GET","POST"])
def entrainement():
    if request.method=="POST":
        try:
            dataset=request.form["dataset"]
            id_valide(dataset)
            if not (DATA/f"{dataset}.csv").exists(): raise ValueError("CSV introuvable.")
            cible=request.form.get("cible","").strip()
            positive=request.form.get("positive","").strip()
            if not cible or not positive: raise ValueError("Précisez la cible et la classe positive.")
            epochs=entier("epochs",60,1,300)
            parametres=dict(epochs=epochs,batch_size=entier("batch_size",256,16,1024),
                n_splits=entier("n_splits",5,2,10),patience=min(15,epochs),warmup_epochs=min(5,epochs),
                n_jobs=entier("n_jobs",4,1,4),random_state=entier("random_state",42,0,2147483647),
                device="cpu",verbose=True)
            with LOCK:
                if any(p.poll() is None for p in PROCESSUS.values()):
                    raise ValueError("Un entraînement est déjà en cours.")
                # Le serveur redémarré ne doit pas relancer un travail potentiellement actif.
                if any(t["etat"] in ("en_attente","en_cours") for t in travaux()):
                    raise ValueError("Un travail est marqué actif. Consultez son journal avant de relancer.")
                identifiant=uuid4().hex
                dossier=JOBS/identifiant
                dossier.mkdir()
                ecrire_json(dossier/"demande.json",dict(dataset=dataset,cible=cible,positive=positive,
                    exclure=request.form.get("exclure",""),parametres=parametres))
                ecrire_json(dossier/"statut.json",dict(id=identifiant,etat="en_attente",date=datetime.now().isoformat(),message="Démarrage du moteur"))
                try:
                    with (dossier/"journal.log").open("ab") as log:
                        PROCESSUS[identifiant]=subprocess.Popen([sys.executable,"-u",str(BASE/"worker.py"),identifiant],
                            cwd=BASE,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,"PYTHONIOENCODING":"utf-8","LOKY_MAX_CPU_COUNT":"4"})
                except OSError:
                    ecrire_json(dossier/"statut.json",dict(id=identifiant,etat="erreur",date=datetime.now().isoformat(),message="Impossible de lancer Python."))
                    raise
            return redirect(url_for("travail",identifiant=identifiant))
        except (ValueError,OSError,KeyError) as e: flash(str(e),"error")
    return render_template("entrainement.html",jeux=jeux(),travaux=travaux())

@app.get("/entrainement/<identifiant>")
def travail(identifiant):
    try: etat=etat_travail(identifiant)
    except (ValueError,OSError): abort(404)
    fichiers=sorted(n for n in REPORTS if (JOBS/identifiant/n).is_file())
    return render_template("travail.html",etat=etat,fichiers=fichiers)

@app.get("/api/entrainement/<identifiant>")
def suivi(identifiant):
    try: etat=etat_travail(identifiant)
    except (ValueError,OSError): abort(404)
    log=JOBS/identifiant/"journal.log"
    texte=""
    if log.exists():
        with log.open("rb") as f:
            f.seek(max(0,log.stat().st_size-32000))
            texte=f.read().decode("utf-8",errors="replace")
    return jsonify({**etat,"journal":texte})

@app.route("/prediction",methods=["GET","POST"])
def prediction():
    r=None
    if request.method=="POST":
        try:
            df=charger_dataset(DATA,request.form["dataset"])
            m=ModeleInference(chemin_modele(request.form["modele"]))
            manquantes=[c for c in m.variables if c not in df]
            if manquantes: raise ValueError("Colonnes absentes du CSV : "+", ".join(manquantes[:20])+( "…" if len(manquantes)>20 else ""))
            seuil=float(request.form.get("seuil","0.5"))
            if not np.isfinite(seuil) or not 0<=seuil<=1: raise ValueError("Le seuil doit être compris entre 0 et 1.")
            X=tableaux_numeriques(df,m.variables)
            p=m.predict_proba(X)[:,1]
            pred=(p>=seuil).astype(int)
            out=pd.DataFrame({"Observation":np.arange(1,len(X)+1),"Score_positif":p,
                "Classe_predite":np.asarray(m.etiquettes)[pred],"Incompletude_pct":X.isna().mean(axis=1).to_numpy()*100})
            mesures=None
            avertissement=None
            if m.cible in df:
                labels=df[m.cible].astype(str).str.strip()
                mapping={str(label):i for i,label in enumerate(m.etiquettes)}
                if set(labels.unique()).issubset(mapping) and not df[m.cible].isna().any():
                    y=labels.map(mapping).astype(int)
                    mesures=evaluer(y,p,seuil)
                    out["Classe_reelle"]=labels
                elif m.etiquettes==["neg","pos"] and set(labels.unique()).issubset({"0","1"}) and not df[m.cible].isna().any():
                    mesures=evaluer(labels.astype(int),p,seuil)
                    out["Classe_reelle"]=labels
                else: avertissement="Cible présente mais non compatible : métriques non calculées."
            nom=f"predictions_{uuid4().hex}.csv"
            export=out.copy()
            for col in ("Classe_predite","Classe_reelle"):
                if col in export: export[col]=export[col].map(safe_csv_label)
            export.to_csv(EXPORTS/nom,index=False,encoding="utf-8-sig")
            if mesures is not None:
                nom_mesures=nom.replace("predictions_","evaluation_")
                pd.DataFrame([mesures]).to_csv(EXPORTS/nom_mesures,index=False,encoding="utf-8-sig")
            r=dict(total=len(out),positifs=int(pred.sum()),negatifs=int((1-pred).sum()),seuil=seuil,
                   table=out.head(30).to_dict("records"),fichier=nom,mesures=mesures,labels=m.etiquettes,
                   ignorees=[c for c in df if c not in m.variables and c!=m.cible],avertissement=avertissement)
        except (ValueError,OSError,KeyError,RuntimeError,ImportError,TypeError) as e: flash(f"Prédiction impossible : {e}","error")
        except Exception as e:
            app.logger.exception("Erreur de chargement ou d'inférence")
            flash(f"Checkpoint incompatible ou erreur d'inférence : {type(e).__name__}. Consultez le terminal.","error")
    return render_template("prediction.html",jeux=jeux(),modeles=modeles(),resultat=r)

@app.get("/rapports")
def rapports():
    return render_template("rapports.html",exports=sorted(p.name for p in EXPORTS.glob("*.csv")),travaux=travaux())

@app.get("/exports/<nom>")
def export_csv(nom):
    if not re.fullmatch(r"(qualite_[a-f0-9]{32}_(variables|observations)|predictions_[a-f0-9]{32}|evaluation_[a-f0-9]{32})\.csv",nom): abort(404)
    return send_from_directory(EXPORTS,nom,as_attachment=True)

@app.get("/travaux/<identifiant>/<nom>")
def export_travail(identifiant,nom):
    try: id_valide(identifiant)
    except ValueError: abort(404)
    if nom not in REPORTS: abort(404)
    return send_from_directory(JOBS/identifiant,nom,as_attachment=True)

@app.get("/sante")
def sante():
    return jsonify(serveur="ok",dependances={n:importlib.util.find_spec(n) is not None for n in ("torch","xgboost","lightgbm")},modeles=len(modeles()))

if __name__=="__main__":
    # Serveur de démonstration locale uniquement, sans rechargement automatique.
    app.run(host="127.0.0.1",port=5000,debug=False,use_reloader=False)
