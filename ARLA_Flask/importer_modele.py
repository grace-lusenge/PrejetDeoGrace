"""Copier un checkpoint ARLA local de confiance dans le dossier de l'application."""
import argparse
import shutil
from pathlib import Path
import math
from model_service import ModeleInference
from data_service import ecrire_json

BASE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",nargs="?",help="Chemin exact du checkpoint .pt")
    p.add_argument("--seuil",type=float,default=.5,help="Seuil validé à utiliser (défaut : 0,5)")
    p.add_argument("--remplacer",action="store_true",help="Autoriser le remplacement du modèle importé")
    args=p.parse_args()
    if not math.isfinite(args.seuil) or not 0<=args.seuil<=1:
        p.error("Le seuil doit être compris entre 0 et 1.")
    if args.checkpoint: source=Path(args.checkpoint).expanduser().resolve()
    else:
        candidats=sorted(x.resolve() for x in BASE.parent.rglob("modele_arla_reference_*.pt") if BASE not in x.resolve().parents)
        if len(candidats)!=1:
            print("Aucun checkpoint unique trouvé. Indiquez le chemin exact.")
            for c in candidats: print("  ",c)
            p.error('Exemple : python importer_modele.py "D:\\projet\\modele_arla_reference_ABC.pt"')
        source=candidats[0]
    if not source.is_file() or source.suffix.lower()!=".pt": p.error("Checkpoint .pt introuvable.")
    dest=BASE/"modeles"/"arla_reference.pt"
    if dest.exists() and source!=dest.resolve() and not args.remplacer:
        p.error("Un modèle de référence existe. Utilisez --remplacer seulement si souhaité.")
    # Validation avant copie. Échec sans toucher au modèle déjà présent.
    m=ModeleInference(source)
    dest.parent.mkdir(exist_ok=True)
    if source!=dest.resolve():
        tmp=dest.with_suffix(".tmp")
        shutil.copy2(source,tmp)
        tmp.replace(dest)
    ecrire_json(dest.with_suffix(".json"),{"nom":dest.name,"origine":source.name,
        "variables":len(m.variables),"etiquettes":m.etiquettes,"cible":m.cible,
        "seuil":args.seuil,"sha256":m.sha256})
    print(f"Modèle importé et validé : {dest}")
    print(f"{len(m.variables)} variables ; seuil de décision {args.seuil}.")
    print("Vérifiez les prédictions sur un CSV connu avant toute utilisation opérationnelle.")

if __name__=="__main__": main()
