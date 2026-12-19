"""Utilitaires de chargement du format .pt du notebook, sans pickle arbitraire."""
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, roc_auc_score, average_precision_score, confusion_matrix, brier_score_loss)

def evaluer(y, p, seuil=.5):
    y = np.asarray(y,dtype=int)
    p = np.asarray(p,dtype=float)
    pred = (p >= seuil).astype(int)
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    res = {"Seuil":float(seuil),"Accuracy":float(accuracy_score(y,pred)),
       "Precision":float(precision_score(y,pred,zero_division=0)),
       "Recall":float(recall_score(y,pred,zero_division=0)),
       "F1_score":float(f1_score(y,pred,zero_division=0)),
       "F1_macro":float(f1_score(y,pred,average="macro",zero_division=0)),
       "Balanced_Accuracy":float(balanced_accuracy_score(y,pred)),
       "Average_Precision":float(average_precision_score(y,p)) if len(np.unique(y))==2 else None,
       "ROC_AUC":float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
       "Brier_Score":float(brier_score_loss(y,p)),
       "TN":int(tn),"FP":int(fp),"FN":int(fn),"TP":int(tp)}
    return res

class ModeleInference:
    def __init__(self, chemin):
        import torch
        import inspect
        from arla_core import ARLANetwork, ARLARobustPreprocessor
        # Ne charger que les checkpoints de recherche locaux et approuvés.
        ck = torch.load(chemin,map_location="cpu",weights_only=True)
        self.variables = list(ck["variables"])
        self.classes = list(ck.get("classes",[0,1]))
        self.etiquettes = list(ck.get("etiquettes_affichage",["neg","pos"]))
        self.cible = ck.get("cible","class")
        if len(self.classes)!=2 or ck["num_classes"] != 2:
            raise ValueError("L'application prend en charge la classification binaire.")
        if len(self.variables)*2 != ck["input_dim"]:
            raise ValueError("Dimensions incompatibles dans le checkpoint.")
        self.preprocesseur = ARLARobustPreprocessor(epsilon=ck["epsilon"],clip=ck["clip"])
        self.preprocesseur.feature_names_in_ = np.asarray(self.variables)
        self.preprocesseur.n_features_in_ = len(self.variables)
        for attr,cle in [("medianes_","medianes"),("echelles_","echelles"),("variables_evaluables_","variables_evaluables")]:
            setattr(self.preprocesseur,attr,ck[cle].cpu().numpy())
        if not np.isfinite(self.preprocesseur.echelles_).all() or (self.preprocesseur.echelles_<=0).any():
            raise ValueError("Échelles invalides dans le checkpoint.")
        config = ck["configuration"]
        # Compatibilité avec le module initial et le module exporté du notebook.
        if "input_dim" in inspect.signature(ARLANetwork).parameters:
            self.reseau = ARLANetwork(input_dim=ck["input_dim"],num_classes=2,
                                     hidden_layers=tuple(config["hidden_layers"]),dropout=config["dropout"])
        else:
            self.reseau = ARLANetwork(ck["input_dim"],2,tuple(config["hidden_layers"]),config["dropout"])
        self.reseau.load_state_dict(ck["model_state_dict"],strict=True)
        self.reseau.eval()
        torch.set_num_threads(4)
        self.batch_size = int(config.get("batch_size",256))
        self.pertinence = ck.get("pertinence")
        self.sha256 = hashlib.sha256(chemin.read_bytes()).hexdigest()

    def predict_proba(self,X):
        import torch
        R=self.preprocesseur.transform(X)
        morceaux=[]
        with torch.inference_mode():
            for i in range(0,len(R),self.batch_size):
                morceaux.append(torch.softmax(self.reseau(torch.from_numpy(R[i:i+self.batch_size])),dim=1).numpy())
        P=np.vstack(morceaux)
        if not np.isfinite(P).all() or not np.allclose(P.sum(1),1):
            raise ValueError("Prédictions non valides.")
        return P

def sauvegarder_modele(modele, chemin, etiquettes, cible):
    import torch
    pre=modele.preprocesseur_
    ck={"model_state_dict":{k:v.detach().cpu() for k,v in modele.model_.state_dict().items()},
        "configuration":modele.get_params(), "input_dim":2*len(pre.feature_names_in_),
        "num_classes":2,"classes":[0,1],"etiquettes_affichage":etiquettes,"cible":cible,
        "variables":pre.feature_names_in_.tolist(),"medianes":torch.tensor(pre.medianes_),
        "echelles":torch.tensor(pre.echelles_),"variables_evaluables":torch.tensor(pre.variables_evaluables_),
        "epsilon":float(pre.epsilon),"clip":float(pre.clip),
        "pertinence":torch.tensor(modele.analyseur_.pertinence_),
        "meilleure_epoque":int(modele.meilleure_epoque_),"meilleure_AP":float(modele.meilleur_score_)}
    tmp=chemin.with_suffix(".tmp")
    torch.save(ck,tmp)
    tmp.replace(chemin)
