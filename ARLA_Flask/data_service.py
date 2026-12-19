"""Lecture contrôlée des CSV et analyse descriptive des données."""
import csv
import io
import json
import re
from pathlib import Path
from uuid import uuid4
import numpy as np
import pandas as pd

MAX_ROWS = 100_000
MAX_COLS = 501
MAX_BYTES = 160 * 1024 * 1024
ID_RE = re.compile(r"^[a-f0-9]{32}$")

def lire_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def ecrire_json(path, objet):
    # Écriture atomique : le tableau de bord ne lit pas de JSON partiel.
    path = Path(path)
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(objet, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)

def id_valide(identifiant):
    if not ID_RE.fullmatch(str(identifiant)):
        raise ValueError("Identifiant invalide.")
    return identifiant

def lire_csv(contenu):
    """Accepte les CSV ordinaires et les CSV APS avec préambule descriptif."""
    if not contenu or len(contenu) > MAX_BYTES:
        raise ValueError("CSV vide ou supérieur à 160 Mio.")
    try:
        texte = contenu.decode("utf-8-sig")
    except UnicodeDecodeError:
        texte = contenu.decode("cp1252")
    lignes = texte.splitlines()
    nonvides = [i for i, l in enumerate(lignes[:200]) if l.strip()]
    if not nonvides:
        raise ValueError("En-tête CSV introuvable.")
    debut = nonvides[0]
    for i in nonvides:
        # Le jeu de données APS possède un préambule avant class,aa_000,...
        if re.match(r'^\s*"?class"?\s*[,;\t]\s*"?aa_000"?', lignes[i], re.I):
            debut = i
            break
    extrait = "\n".join(lignes[debut:debut + 12])
    try:
        separateur = csv.Sniffer().sniff(extrait, delimiters=",;\t").delimiter
    except csv.Error:
        separateur = max([",", ";", "\t"], key=lambda d: lignes[debut].count(d))
    colonnes = [s.strip() for s in next(csv.reader([lignes[debut]], delimiter=separateur))]
    if len(colonnes) < 1 or len(colonnes) > MAX_COLS or any(not c for c in colonnes):
        raise ValueError("En-tête invalide ou plus de 501 colonnes.")
    if len(set(colonnes)) != len(colonnes):
        raise ValueError("Les noms des colonnes doivent être uniques.")
    df = pd.read_csv(io.StringIO(texte), skiprows=debut, sep=separateur,
                     na_values=["na", "NA", "?", "NaN", "null"], nrows=MAX_ROWS + 1)
    df.columns = df.columns.str.strip()
    if len(df) == 0 or len(df) > MAX_ROWS:
        raise ValueError("Le fichier doit contenir de 1 à 100 000 observations.")
    if df.shape[1] != len(colonnes) or not isinstance(df.index, pd.RangeIndex):
        raise ValueError("Nombre de colonnes incohérent.")
    return df

def enregistrer_dataset(dossier, nom, contenu):
    df = lire_csv(contenu)
    identifiant = uuid4().hex
    meta = {"id": identifiant, "nom": str(nom)[:200], "lignes": int(len(df)),
            "colonnes": int(df.shape[1]), "manquantes": int(df.isna().sum().sum()),
            "noms_colonnes": df.columns.tolist()}
    (dossier / f"{identifiant}.csv").write_bytes(contenu)
    ecrire_json(dossier / f"{identifiant}.json", meta)
    return meta

def charger_dataset(dossier, identifiant):
    id_valide(identifiant)
    chemin = dossier / f"{identifiant}.csv"
    if not chemin.is_file():
        raise ValueError("Jeu de données introuvable.")
    return lire_csv(chemin.read_bytes())

def tableaux_numeriques(df, colonnes):
    if not colonnes:
        raise ValueError("Aucune variable explicative sélectionnée.")
    if len(colonnes) > 500:
        raise ValueError("Maximum 500 variables explicatives.")
    X = df[colonnes].copy()
    for colonne in colonnes:
        try:
            X[colonne] = pd.to_numeric(X[colonne], errors="raise")
        except (TypeError, ValueError):
            raise ValueError(f"Variable non numérique : {colonne}. Excluez-la ou encodez-la.")
    X = X.astype(np.float64)
    if np.isinf(X.to_numpy()).any():
        raise ValueError("Les valeurs infinies doivent être corrigées avant le traitement.")
    return X

def selection_variables(df, cible="", exclure=""):
    exclusions = {x.strip() for x in exclure.split(",") if x.strip()}
    if cible:
        if cible not in df:
            raise ValueError(f"Colonne cible inconnue : {cible}")
        exclusions.add(cible)
    inconnues = exclusions.difference(df.columns)
    if inconnues:
        raise ValueError("Colonnes à exclure inconnues : " + ", ".join(sorted(inconnues)))
    return [c for c in df.columns if c not in exclusions]

def analyse_qualite(X):
    """Audit descriptif sans étiquette : pas de Q complet ni de fiabilité OOF."""
    import warnings
    v = X.to_numpy(dtype=float)
    manque = np.isnan(v)
    z = np.sign(v) * np.log1p(np.abs(v))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmedian(z, axis=0)
        mad = np.nanmedian(np.abs(z-m), axis=0)
        iqr = np.nanpercentile(z, 75, axis=0)-np.nanpercentile(z,25,axis=0)
        s = np.nanstd(z, axis=0)
    e = 1.4826 * mad
    e = np.where(e > 1e-12, e, iqr/1.349)
    e = np.where(e > 1e-12, e, s)
    evaluable = np.isfinite(e) & (e > 1e-12)
    Z = (z - np.where(np.isfinite(m),m,0)) / np.where(evaluable,e,1)
    disponibles = ~manque & evaluable
    exces = np.where(disponibles, np.maximum(np.abs(Z)-3.5,0),0)
    A = -np.expm1(-0.5*exces)
    denom = disponibles.sum(axis=0)
    atyp = np.divide(A.sum(axis=0),denom, out=np.full(len(denom),np.nan),where=denom>0)
    tableau = pd.DataFrame({"Variable": X.columns, "Manquantes": manque.sum(0),
        "Incompletude_pct": manque.mean(0)*100, "Atypicite_moyenne": atyp,
        "Evaluable": evaluable, "Valeurs_distinctes": X.nunique().to_numpy()})
    lignes = pd.DataFrame({"Observation": np.arange(1,len(X)+1),
        "Incompletude": manque.mean(1),
        "Atypicite_effective_uniforme": A.mean(1),
        "Couverture": disponibles.mean(1)})
    return tableau.sort_values("Incompletude_pct",ascending=False), lignes

def empreintes(X):
    v = X.to_numpy(dtype=float,copy=True)
    v[v == 0] = 0.0
    v[np.isnan(v)] = np.nan
    return pd.util.hash_pandas_object(pd.DataFrame(v),index=False).to_numpy()
