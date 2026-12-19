"""Test d'intégration : entraînement réel sur un petit jeu synthétique."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4
import importlib.util
import numpy as np
import pandas as pd
import worker
import app as web
from data_service import enregistrer_dataset,ecrire_json,lire_json
from model_service import ModeleInference

@unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("torch","xgboost","lightgbm")), "Dépendances d'entraînement manquantes")
class MoteurTest(unittest.TestCase):
    def test_entrainement_rechargement_prediction(self):
        with tempfile.TemporaryDirectory() as tmp:
            b=Path(tmp)
            for d in ("donnees","modeles","resultats","exports"): (b/d).mkdir()
            rng=np.random.default_rng(42)
            X=rng.normal(size=(120,4))
            y=np.where(X[:,0]+X[:,1]>.7,"pos","neg")
            X[::7,0]=np.nan
            df=pd.DataFrame(X,columns=["x1","x2","x3","x4"])
            df["class"]=y
            meta=enregistrer_dataset(b/"donnees","synthetique.csv",df.to_csv(index=False).encode())
            identifiant=uuid4().hex
            d=b/"resultats"/identifiant
            d.mkdir()
            ecrire_json(d/"demande.json",dict(dataset=meta["id"],cible="class",positive="pos",exclure="",
                parametres=dict(epochs=3,batch_size=32,n_splits=2,n_jobs=2,patience=3,
                warmup_epochs=1,random_state=42,device="cpu",verbose=False)))
            with patch.object(worker,"BASE",b):
                worker.main(identifiant)
            st=lire_json(d/"statut.json")
            self.assertEqual(st["etat"],"termine")
            m=ModeleInference(b/"modeles"/st["modele"])
            p=m.predict_proba(df[m.variables])
            self.assertEqual(p.shape,(120,2))
            self.assertTrue(np.allclose(p.sum(1),1))
            with patch.multiple(web,DATA=b/"donnees",MODELS=b/"modeles",JOBS=b/"resultats",EXPORTS=b/"exports"):
                c=web.app.test_client()
                c.get("/")
                with c.session_transaction() as s: csrf=s["csrf"]
                r=c.post("/prediction",data=dict(csrf=csrf,dataset=meta["id"],modele=st["modele"],seuil=".5"))
                self.assertEqual(r.status_code,200)
                self.assertIn("Aperçu des prédictions",r.data.decode())
                self.assertEqual(len(list((b/"exports").glob("*.csv"))),2)
                pred=pd.read_csv(next((b/"exports").glob("predictions_*.csv")))
                self.assertTrue(np.allclose(pred["Score_positif"],p[:,1],atol=1e-6))
if __name__=="__main__": unittest.main()
