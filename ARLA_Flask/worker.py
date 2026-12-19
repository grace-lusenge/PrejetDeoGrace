"""Processus d'entraînement isolé de Flask. Un travail par invocation."""
import sys
import os
import traceback
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from data_service import (lire_json,ecrire_json,charger_dataset,tableaux_numeriques,
                          selection_variables,empreintes,id_valide)
from model_service import evaluer,sauvegarder_modele

BASE=Path(__file__).resolve().parent

def partitionner(X,y,seed):
    groupes=empreintes(X)
    if len(np.unique(groupes))==len(X):
        t,v=train_test_split(np.arange(len(X)),test_size=.2,stratify=y,random_state=seed)
    else:
        n=min(5,min(len(np.unique(groupes[y.to_numpy()==c])) for c in [0,1]))
        candidats=[]
        for k in range(n,1,-1):
            cv=StratifiedGroupKFold(n_splits=k,shuffle=True,random_state=seed)
            candidats=[(t,v) for t,v in cv.split(X,y,groupes)
                       if y.iloc[t].nunique()==2 and y.iloc[v].nunique()==2
                       and y.iloc[t].value_counts().min()>=2]
            if candidats: break
        if not candidats:
            raise ValueError("Impossible de séparer les groupes en conservant les deux classes.")
        t,v=min(candidats,key=lambda tv:abs(len(tv[1])/len(X)-.2)+abs(y.iloc[tv[1]].mean()-y.mean()))
    if np.intersect1d(groupes[t],groupes[v]).size:
        raise ValueError("Fuite de doublons entre les partitions.")
    return t,v

def main(identifiant):
    id_valide(identifiant)
    dossier=BASE/"resultats"/identifiant
    demande=lire_json(dossier/"demande.json")
    statut=dossier/"statut.json"
    def maj(etat,**extra):
        ecrire_json(statut,{"etat":etat,"id":identifiant,"date":datetime.now().isoformat(),**extra})
    try:
        maj("en_cours",pid=os.getpid(),message="Vérification des données")
        from arla_core import ARLAClassifier
        df=charger_dataset(BASE/"donnees",demande["dataset"])
        cible=demande["cible"]
        X=tableaux_numeriques(df,selection_variables(df,cible,demande["exclure"]))
        if df[cible].isna().any(): raise ValueError("La cible contient des étiquettes manquantes.")
        labels=df[cible].astype(str).str.strip()
        cats=sorted(labels.unique().tolist())
        pos=demande["positive"]
        if len(cats)!=2 or pos not in cats:
            raise ValueError(f"Deux classes obligatoires; classe positive choisie parmi {cats}.")
        neg=next(c for c in cats if c!=pos)
        y=(labels==pos).astype(int)
        if y.value_counts().min()<6:
            raise ValueError("Au moins six observations par classe sont nécessaires.")
        t,v=partitionner(X,y,demande["parametres"]["random_state"])
        print(f"Partition développement : {len(t)} apprentissage, {len(v)} validation; doublons sans fuite.",flush=True)
        maj("en_cours",pid=os.getpid(),message="Entraînement ARLA (voir journal)")
        m=ARLAClassifier(**demande["parametres"])
        m.fit(X.iloc[t],y.iloc[t],X_val=X.iloc[v],y_val=y.iloc[v])
        p=m.predict_proba(X.iloc[v])[:,1]
        mesures=evaluer(y.iloc[v],p,.5)
        mesures.update({"Partition":"Validation interne","Observations_apprentissage":len(t),
                        "Observations_validation":len(v),"Meilleure_epoque":int(m.meilleure_epoque_)})
        m.historique_.to_csv(dossier/"historique.csv",index=False,encoding="utf-8-sig")
        m.diagnostic_final_.to_csv(dossier/"diagnostic.csv",index=True,encoding="utf-8-sig")
        pd.DataFrame([mesures]).to_csv(dossier/"performances.csv",index=False,encoding="utf-8-sig")
        pd.DataFrame({"Classe_reelle":y.iloc[v],"Probabilite_positive":p}).to_csv(dossier/"predictions.csv",encoding="utf-8-sig")
        nom=f"arla_{identifiant}.pt"
        sauvegarder_modele(m,BASE/"modeles"/nom,[neg,pos],cible)
        ecrire_json(BASE/"modeles"/f"arla_{identifiant}.json",
                     {"nom":nom,"etiquettes":[neg,pos],"variables":len(X.columns),
                     "cible":cible,"origine":"Entraînement local","mesures":mesures})
        maj("termine",message="Modèle sauvegardé",modele=nom,mesures=mesures)
        print("ENTRAÎNEMENT TERMINÉ.",flush=True)
    except Exception as e:
        traceback.print_exc()
        maj("erreur",message=str(e))
        raise

if __name__=="__main__":
    main(sys.argv[1])
