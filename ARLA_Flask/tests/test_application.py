"""Vérifications reproductibles sans utiliser de données réelles ni de checkpoint privé."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import app as web
from data_service import lire_csv, analyse_qualite, tableaux_numeriques, empreintes
from worker import partitionner
from model_service import evaluer

class ApplicationTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        racine=Path(self.tmp.name)
        dossiers={k:racine/k for k in ('DATA','MODELS','JOBS','EXPORTS')}
        for p in dossiers.values(): p.mkdir()
        self.patch=patch.multiple(web,**dossiers)
        self.patch.start()
        self.client=web.app.test_client()
        self.client.get('/')
        with self.client.session_transaction() as s: self.csrf=s['csrf']
    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()
    def test_pages(self):
        for route in ('/','/donnees','/qualite','/entrainement','/prediction','/rapports','/sante'):
            self.assertEqual(self.client.get(route).status_code,200,route)
    def test_import_et_audit(self):
        r=self.client.post('/donnees',data={'csrf':self.csrf,'fichier':(io.BytesIO(b'class,x,y\nneg,1,na\npos,2,3\nneg,5,4\n'),'exemple.csv')},follow_redirects=True)
        self.assertIn(b'Importation r',r.data)
        dataset=web.jeux()[0]
        self.assertEqual(dataset['lignes'],3)
        r=self.client.post('/qualite',data={'csrf':self.csrf,'dataset':dataset['id'],'cible':'class'})
        self.assertEqual(r.status_code,200)
        self.assertIn(b'Variables les plus',r.data)
        fichiers=list(web.EXPORTS.glob('*.csv'))
        self.assertEqual(len(fichiers),2)
        for p in fichiers:
            with self.client.get('/exports/'+p.name) as response:
                self.assertEqual(response.status_code,200)
        self.assertEqual(self.client.get('/exports/secret.csv').status_code,404)
    def test_protection(self):
        self.assertEqual(self.client.post('/donnees',data={}).status_code,400)
        self.assertEqual(self.client.get('/api/entrainement/invalide').status_code,404)
    def test_csv_et_scores(self):
        df=lire_csv(b'Description\n\nclass,aa_000,ab_000\nneg,1,na\npos,2,5\n')
        self.assertEqual(df.shape,(2,3))
        X=tableaux_numeriques(df,['aa_000','ab_000'])
        v,l=analyse_qualite(X)
        self.assertEqual(int(v.Manquantes.sum()),1)
        self.assertTrue(l.Incompletude.between(0,1).all())
        with self.assertRaises(ValueError): lire_csv(b'a,a\n1,2\n')
        with self.assertRaises(ValueError): tableaux_numeriques(pd.DataFrame({'a':['abc']}),['a'])
    def test_partition_groupes_et_evaluation(self):
        X=pd.DataFrame({'x':np.repeat(np.arange(40),2)})
        y=pd.Series(np.repeat(np.arange(40)%2,2))
        t,v=partitionner(X,y,42)
        g=empreintes(X)
        self.assertEqual(len(np.intersect1d(g[t],g[v])),0)
        self.assertEqual(evaluer([0,0,1,1],[.1,.8,.9,.6],.5)['FP'],1)
        self.assertAlmostEqual(evaluer([0,0,1,1],[.1,.2,.9,.6],.5)['Average_Precision'],1)

if __name__=='__main__': unittest.main()
