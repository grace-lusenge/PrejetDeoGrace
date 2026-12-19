"""ARLA — moteur d'apprentissage adaptatif pour données tabulaires.
Implémentation de la conception mathématique validée dans conceptionARLA.
Les données de validation servent uniquement à l'arrêt anticipé.
"""
import time
import copy
import warnings
import numpy as np
import pandas as pd
from scipy.special import xlogy
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, balanced_accuracy_score
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F


def _table(X):
    """Exiger un tableau numérique, sans colonnes dupliquées ni valeurs infinies."""
    X = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    if X.empty or not X.columns.is_unique:
        raise ValueError("Tableau vide ou noms de variables dupliqués.")
    X = X.astype(np.float64)
    if np.isinf(X.to_numpy()).any():
        raise ValueError("Valeurs infinies : nettoyer les données avant ARLA.")
    return X


def _labels(y, X):
    """Éviter toute association accidentelle entre observations et étiquettes."""
    if isinstance(y, pd.Series) and not y.index.equals(X.index):
        raise ValueError("Les indices de X et y ne correspondent pas.")
    y = np.asarray(y)
    if y.ndim != 1 or len(y) != len(X) or pd.isna(y).any():
        raise ValueError("Étiquettes manquantes, dimensions ou longueur invalides.")
    return y


def _empreintes(X):
    # Normaliser les zéros signés avant hachage ; ne pas utiliser l'index.
    # Les empreintes servent uniquement à empêcher les doublons inter-plis.
    valeurs = X.to_numpy(copy=True)
    valeurs[valeurs == 0] = 0.0
    valeurs[np.isnan(valeurs)] = np.nan
    return pd.util.hash_pandas_object(pd.DataFrame(valeurs), index=False).to_numpy()


class ARLARobustPreprocessor(TransformerMixin, BaseEstimator):
    """Log signé, centrage robuste, troncature et masque d'absence."""
    def __init__(self, epsilon=1e-12, clip=10.0):
        self.epsilon = epsilon
        self.clip = clip

    def fit(self, X, y=None):
        X = _table(X)
        self.feature_names_in_ = X.columns.to_numpy()
        self.n_features_in_ = X.shape[1]
        V = X.to_numpy()
        Z = np.sign(V) * np.log1p(np.abs(V))
        # Les colonnes entièrement manquantes restent présentes.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(Z, axis=0)
            mad = np.nanmedian(np.abs(Z - med), axis=0)
            iqr = np.nanpercentile(Z, 75, axis=0) - np.nanpercentile(Z, 25, axis=0)
            std = np.nanstd(Z, axis=0)
        self.mad_, self.iqr_, self.std_ = mad, iqr, std
        e = 1.4826 * mad
        e = np.where(e > self.epsilon, e, iqr / 1.349)
        e = np.where(e > self.epsilon, e, std)
        self.variables_evaluables_ = np.isfinite(e) & (e > self.epsilon)
        self.echelles_ = np.where(self.variables_evaluables_, e, 1.0)
        self.medianes_ = np.where(np.isfinite(med), med, 0.0)
        return self

    def standardiser(self, X):
        check_is_fitted(self, "echelles_")
        X = _table(X)
        if not np.array_equal(X.columns.to_numpy(), self.feature_names_in_):
            raise ValueError("Variables incompatibles : conserver les colonnes et leur ordre.")
        V = X.to_numpy()
        return (np.sign(V) * np.log1p(np.abs(V)) - self.medianes_) / self.echelles_

    def transform(self, X):
        Z = self.standardiser(X)
        manque = np.isnan(Z)
        valeurs = np.where(manque, 0.0, np.clip(Z, -self.clip, self.clip))
        # Le réseau reçoit deux entrées par variable : valeur + absence.
        return np.concatenate([valeurs, manque], axis=1).astype(np.float32)


class ARLAQualityAnalyzer:
    """Calcul de la pertinence, de l'incomplétude et de l'atypicité."""
    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, y, preprocesseur, representation):
        d = X.shape[1]
        # Information mutuelle des valeurs continues ET des masques binaires.
        mi = mutual_info_classif(
            representation, y, discrete_features=np.r_[np.zeros(d, bool), np.ones(d, bool)],
            n_neighbors=5, random_state=self.random_state
        )
        r = np.maximum(0, 0.5 * mi[:d] + 0.5 * mi[d:])
        r = r / r.sum() if r.sum() > 1e-12 else np.full(d, 1/d)
        self.pertinence_ = 0.9 * r + 0.1 / d
        self.table_pertinence_ = pd.DataFrame({
            "Variable": X.columns, "MI_Valeurs": mi[:d], "MI_Masques": mi[d:],
            "Pertinence": self.pertinence_
        })
        self.preprocesseur_ = preprocesseur
        return self

    def transform(self, X):
        Z = self.preprocesseur_.standardiser(X)
        r = self.pertinence_
        manque = np.isnan(Z)
        disponible = ~manque & self.preprocesseur_.variables_evaluables_[None, :]
        # Atypicité calculée avant troncature, sur les seules variables évaluables.
        A = np.where(disponible, -np.expm1(-0.5 * np.maximum(np.abs(Z)-3.5, 0)), 0.0)
        C = disponible @ r
        B_eff = A @ r
        B = np.divide(B_eff, C, out=np.full(len(X), np.nan), where=C > 1e-12)
        return pd.DataFrame({
            "Incompletude_classique": manque.mean(axis=1),
            "Incompletude_ponderee": manque @ r,
            "Atypicite_ponderee": B,
            "Couverture_atypicite": C,
            "Atypicite_effective": B_eff,
            "Variables_evaluables": disponible.sum(axis=1)
        }, index=X.index)

    @staticmethod
    def qualite(indicateurs, desaccord):
        # Q est borné dans [0.2, 1], sans traiter une absence comme un outlier.
        I = indicateurs["Incompletude_ponderee"].to_numpy()
        B_eff = indicateurs["Atypicite_effective"].to_numpy()
        return 0.2 + 0.8 * np.exp(-I - 0.5 * B_eff - 0.5 * desaccord)


class ARLAUncertaintyEstimator:
    """Consensus hors pli des trois modèles auxiliaires, sans pondération."""
    def __init__(self, n_splits=5, random_state=42, n_jobs=4, verbose=True):
        self.n_splits = n_splits
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose

    def _modeles(self, k):
        # Import différé : un message clair est donné si une dépendance manque.
        try:
            from xgboost import XGBClassifier
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError("Installer xgboost et lightgbm dans le noyau Jupyter.") from exc
        return {
            "HistGradientBoosting": HistGradientBoostingClassifier(
                max_iter=100, learning_rate=0.10, random_state=self.random_state),
            "XGBoost": XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.10,
                subsample=0.8, colsample_bytree=0.8, n_jobs=self.n_jobs,
                eval_metric="logloss" if k == 2 else "mlogloss", random_state=self.random_state),
            "LightGBM": LGBMClassifier(n_estimators=100, learning_rate=0.10,
                verbosity=-1, n_jobs=self.n_jobs, random_state=self.random_state)
        }

    def fit_predict(self, X, y):
        k = len(np.unique(y))
        groupes = _empreintes(X)
        self.doublons_ = len(X) - len(np.unique(groupes))
        # Les observations identiques ne sont jamais réparties entre deux plis.
        limite = min(self.n_splits, int(np.bincount(y).min()))
        if self.doublons_:
            limite = min(limite, min(len(np.unique(groupes[y == c])) for c in range(k)))
        plis = None
        for n in range(limite, 1, -1):
            if self.doublons_:
                cv = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=self.random_state)
                candidats = list(cv.split(X, y, groupes))
            else:
                cv = StratifiedKFold(n_splits=n, shuffle=True, random_state=self.random_state)
                candidats = list(cv.split(X, y))
            if all(len(np.unique(y[t])) == k and len(v) > 0 for t, v in candidats):
                plis = candidats
                self.n_splits_effectif_ = n
                break
        if plis is None:
            raise ValueError("Impossible de former au moins deux plis sans fuite de doublons.")
        P = np.full((len(X), 3, k), np.nan)
        couverture = np.zeros(len(X), dtype=int)
        self.plis_ = np.full(len(X), -1, dtype=int)
        total = len(plis) * 3
        compte = 0
        for i, (t, v) in enumerate(plis, 1):
            if np.intersect1d(groupes[t], groupes[v]).size:
                raise RuntimeError("Fuite entre plis OOF.")
            couverture[v] += 1
            self.plis_[v] = i
            for j, (nom, modele) in enumerate(self._modeles(k).items()):
                # Les arbres acceptent directement les valeurs manquantes.
                with threadpool_limits(limits=self.n_jobs):
                    modele.fit(X.iloc[t], y[t])
                    p = modele.predict_proba(X.iloc[v])
                P[v, j, :] = p[:, np.argsort(modele.classes_)]
                compte += 1
                if self.verbose:
                    print(f"  OOF {compte}/{total} | pli {i} | {nom}", flush=True)
        if not np.all(couverture == 1) or not np.isfinite(P).all() or not np.allclose(P.sum(-1), 1):
            raise RuntimeError("Prédictions OOF incomplètes ou invalides.")
        return P

    @staticmethod
    def indicateurs(P, y):
        k = P.shape[-1]
        H = lambda p: np.clip(-xlogy(p, p).sum(axis=-1) / np.log(k), 0, 1)
        consensus = P.mean(axis=1)
        total = H(consensus)
        individuel = H(P).mean(axis=1)
        coherence = consensus[np.arange(len(y)), y]
        return {
            "Incertitude_totale": total,
            "Incertitude_individuelle": individuel,
            "Desaccord_modeles": np.clip(total - individuel, 0, 1),
            "Coherence_etiquette": coherence,
            "Suspicion_etiquette": 1 - coherence,
            "Confiance_consensus": consensus.max(axis=1)
        }

    @staticmethod
    def fiabilite(coherence, y):
        # Juger la cohérence relativement à la classe observée, pas globalement.
        L = np.ones(len(y))
        D = np.zeros(len(y))
        for c in np.unique(y):
            m = y == c
            s = coherence[m]
            med = np.median(s)
            e = max(1.4826 * np.median(np.abs(s - med)), 0.05)
            D[m] = np.maximum(0, (med - s) / e)
            L[m] = 0.2 + 0.8 * np.exp(-0.5 * D[m])
        return L, D


class ARLAWeightManager:
    """Normalisation par classe et actualisation non cumulative."""
    def __init__(self, eta=0.5, mu=0.9, a=0.5, b=1.0):
        self.eta, self.mu, self.a, self.b = eta, mu, a, b

    def normaliser(self, G, y):
        G = np.asarray(G, dtype=float)
        if not np.isfinite(G).all() or np.any(G <= 0):
            raise ValueError("Qualité globale non strictement positive.")
        k = len(np.unique(y))
        w = np.zeros(len(y))
        for c in np.unique(y):
            m = y == c
            w[m] = G[m] / G[m].mean() * (len(y)/(k*m.sum()))**self.eta
        return w / w.mean()

    def actualiser(self, G, L, p, D, y):
        D = self.mu * D + (1 - self.mu) * (1 - p)
        facteur = np.exp(D * (self.a * L - self.b * (1 - L)))
        return self.normaliser(G * facteur, y), D, facteur

    @staticmethod
    def taille_effective(w):
        return w.sum()**2 / np.square(w).sum()


class ARLANetwork(nn.Module):
    """Perceptron multicouche recevant les valeurs et les masques."""
    def __init__(self, dimension, k, hidden_layers=(128, 64), dropout=0.15):
        super().__init__()
        layers = []
        precedente = dimension
        for h in hidden_layers:
            layers.extend([nn.Linear(precedente, h), nn.ReLU(), nn.Dropout(dropout)])
            precedente = h
        layers.append(nn.Linear(precedente, k))
        self.reseau = nn.Sequential(*layers)

    def forward(self, X):
        return self.reseau(X)


class ARLALoss(nn.Module):
    """Mélange CE/GCE : log-softmax et expm1 pour la stabilité numérique."""
    def __init__(self, kappa=0.90):
        super().__init__()
        if not 0 <= kappa <= 1:
            raise ValueError("kappa hors de [0,1].")
        self.kappa = kappa

    def forward(self, logits, etiquettes, robustesse, poids):
        log_p = F.log_softmax(logits, dim=1).gather(1, etiquettes.long().reshape(-1, 1)).squeeze(1)
        q = robustesse.to(logits).reshape(-1).clamp(1e-6, 1)
        w = poids.to(logits).reshape(-1)
        gce = -torch.expm1(q * log_p) / q
        # Les poids sont normalisés globalement, pas par mini-lot.
        return (w * ((1 - self.kappa) * (-log_p) + self.kappa * gce)).mean()


class ARLAClassifier(ClassifierMixin, BaseEstimator):
    """Estimateur ARLA. fit(X, y, X_val, y_val) ; predict et predict_proba."""
    def __init__(self, hidden_layers=(128, 64), dropout=0.15, epochs=100,
                 batch_size=256, learning_rate=0.001, regularisation=0.0001,
                 patience=15, warmup_epochs=5, update_interval=1,
                 eta=0.50, kappa=0.90, mu=0.90, a=0.50, b=1.00,
                 n_splits=5, random_state=42, device="cpu", n_jobs=4,
                 verbose=True):
        self.hidden_layers = hidden_layers
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.regularisation = regularisation
        self.patience = patience
        self.warmup_epochs = warmup_epochs
        self.update_interval = update_interval
        self.eta = eta
        self.kappa = kappa
        self.mu = mu
        self.a = a
        self.b = b
        self.n_splits = n_splits
        self.random_state = random_state
        self.device = device
        self.n_jobs = n_jobs
        self.verbose = verbose

    def _probabilites(self, representation):
        self.model_.eval()
        device = next(self.model_.parameters()).device
        sorties = []
        with torch.inference_mode():
            for debut in range(0, len(representation), self.batch_size):
                x = torch.as_tensor(representation[debut:debut+self.batch_size], device=device)
                sorties.append(torch.softmax(self.model_(x), dim=1).cpu().numpy())
        return np.vstack(sorties)

    def _validation(self, X, y):
        p = self._probabilites(X)
        pred = p.argmax(axis=1)
        k = len(self.classes_)
        if k == 2:
            ap = average_precision_score(y, p[:, 1])
        else:
            ap = average_precision_score(np.eye(k)[y], p, average="macro")
        return ap, f1_score(y, pred, average="macro", zero_division=0), balanced_accuracy_score(y, pred)

    def fit(self, X, y, X_val=None, y_val=None):
        if not (0 <= self.eta <= 1 and 0 <= self.mu < 1 and 0 <= self.kappa <= 1
                and min(self.a, self.b, self.regularisation) >= 0 and 0 <= self.dropout < 1):
            raise ValueError("Paramètres mathématiques invalides.")
        if min(self.epochs, self.batch_size, self.patience, self.update_interval,
               self.n_jobs) < 1 or self.n_splits < 2 or self.warmup_epochs < 0 or self.learning_rate <= 0:
            raise ValueError("Paramètres d'apprentissage invalides.")
        if (X_val is None) != (y_val is None):
            raise ValueError("Fournir les deux éléments de validation, ou aucun.")
        debut = time.perf_counter()
        X = _table(X)
        y_raw = _labels(y, X)
        self.encodeur_ = LabelEncoder().fit(y_raw)
        self.classes_ = self.encodeur_.classes_
        Y = self.encodeur_.transform(y_raw)
        k = len(self.classes_)
        if k < 2:
            raise ValueError("Au moins deux classes sont nécessaires.")
        xv, yv = None, None
        if X_val is not None:
            X_val = _table(X_val)
            yv = self.encodeur_.transform(_labels(y_val, X_val))
            if len(np.unique(yv)) != k:
                raise ValueError("La validation doit contenir toutes les classes.")
            if not X.columns.equals(X_val.columns):
                raise ValueError("Colonnes de validation incompatibles.")
            if np.intersect1d(_empreintes(X), _empreintes(X_val)).size:
                raise ValueError("Doublons exacts entre apprentissage et validation : revoir la partition.")
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = X.columns.to_numpy()
        torch.manual_seed(self.random_state)
        torch.set_num_threads(self.n_jobs)
        device = torch.device(self.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("GPU CUDA indisponible : choisir device='cpu'.")
        if self.verbose:
            print("1/4 — Prétraitement robuste et pertinence", flush=True)
        self.preprocesseur_ = ARLARobustPreprocessor().fit(X)
        R = self.preprocesseur_.transform(X)
        if X_val is not None:
            xv = self.preprocesseur_.transform(X_val)
        self.analyseur_ = ARLAQualityAnalyzer(self.random_state).fit(X, Y, self.preprocesseur_, R)
        indic = self.analyseur_.transform(X)
        if self.verbose:
            print("2/4 — Estimation OOF de l'incertitude", flush=True)
        self.estimateur_incertitude_ = ARLAUncertaintyEstimator(
            self.n_splits, self.random_state, self.n_jobs, self.verbose)
        P = self.estimateur_incertitude_.fit_predict(X, Y)
        u = self.estimateur_incertitude_.indicateurs(P, Y)
        U = u["Desaccord_modeles"]
        Q = self.analyseur_.qualite(indic, U)
        L, deviation = self.estimateur_incertitude_.fiabilite(u["Coherence_etiquette"], Y)
        G = Q * L
        risque = 0.2*(1-Q) + 0.7*(1-L) + 0.1*U
        q = 0.05 + 0.65 * risque
        self.gestionnaire_poids_ = ARLAWeightManager(self.eta, self.mu, self.a, self.b)
        w = self.gestionnaire_poids_.normaliser(G, Y)
        self.poids_initiaux_ = w.copy()
        D = np.zeros(len(Y))
        diag = indic.assign(**u, Classe=y_raw, Qualite_informationnelle=Q,
            Fiabilite_etiquette=L, Deviation_etiquette=deviation,
            Qualite_globale=G, Risque_individuel=risque, Robustesse_individuelle=q,
            Poids_initial=w, Pli_OOF=self.estimateur_incertitude_.plis_)
        self.diagnostic_initial_ = diag
        if self.verbose:
            print("3/4 — Initialisation du réseau neuronal", flush=True)
        self.model_ = ARLANetwork(R.shape[1], k, self.hidden_layers, self.dropout).to(device)
        self.nombre_parametres_ = sum(p.numel() for p in self.model_.parameters())
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.learning_rate)
        loss_fn = ARLALoss(self.kappa)
        # Les tenseurs sont conservés sur CPU et déplacés mini-lot par mini-lot.
        R_t = torch.from_numpy(R)
        Y_t = torch.from_numpy(Y.astype(np.int64))
        q_t = torch.from_numpy(q.astype(np.float32))
        rng = torch.Generator().manual_seed(self.random_state)
        historique = []
        adaptation_precedente = False
        best = None
        best_score = -np.inf
        stagnation = 0
        if self.verbose:
            print("4/4 — Apprentissage adaptatif", flush=True)
        for epoch in range(1, self.epochs+1):
            t0 = time.perf_counter()
            self.model_.train()
            # w correspond aux poids utilisés pendant CETTE époque.
            w_utilise = w.copy()
            D_utilisee = D.copy()
            w_t = torch.from_numpy(w_utilise.astype(np.float32))
            cumul = 0.0
            ordre = torch.randperm(len(Y), generator=rng)
            for idx in ordre.split(self.batch_size):
                opt.zero_grad()
                logits = self.model_(R_t[idx].to(device))
                perte = loss_fn(logits, Y_t[idx].to(device), q_t[idx].to(device), w_t[idx].to(device))
                # Pénalité L2 explicite prévue dans la conception.
                if self.regularisation:
                    perte = perte + 0.5*self.regularisation*sum(p.square().sum() for p in self.model_.parameters())
                if not torch.isfinite(perte):
                    raise RuntimeError("Perte non finie : entraînement interrompu.")
                perte.backward()
                opt.step()
                cumul += float(perte.detach().cpu()) * len(idx)
            loss_moy = cumul / len(Y)
            ap, f1, ba = self._validation(xv, yv) if xv is not None else (np.nan, np.nan, np.nan)
            score = ap if xv is not None else -loss_moy
            # Historique du modèle et des poids réellement employés à l'époque.
            masses = np.bincount(Y, weights=w_utilise)
            adapter = epoch >= self.warmup_epochs and (epoch-self.warmup_epochs) % self.update_interval == 0
            historique.append(dict(Epoque=epoch, Loss_train=loss_moy, AP_validation=ap,
                F1_macro_validation=f1, Balanced_accuracy_validation=ba,
                Poids_minimal=w_utilise.min(), Poids_maximal=w_utilise.max(),
                Poids_moyen=w_utilise.mean(), Taille_effective=self.gestionnaire_poids_.taille_effective(w_utilise),
                Rapport_masses=masses.max()/masses.min(), Difficulte_moyenne=D_utilisee.mean(),
                Adaptation=adaptation_precedente,
                Duree_epoque=time.perf_counter()-t0))
            if score > best_score + 1e-6:
                best_score = score
                self.meilleure_epoque_ = epoch
                best = (copy.deepcopy(self.model_.state_dict()), w_utilise, D_utilisee)
                stagnation = 0
            else:
                stagnation += 1
            if self.verbose:
                print(f"Époque {epoch:03d}/{self.epochs} | perte {loss_moy:.5f} | AP val {ap:.5f} | ESS {historique[-1]['Taille_effective']:.0f}", flush=True)
            # Pour le prochain passage : réestimer les poids sur le train uniquement.
            if xv is not None and stagnation >= self.patience:
                if self.verbose:
                    print("Arrêt anticipé.", flush=True)
                break
            adaptation_precedente = False
            if adapter and epoch < self.epochs:
                p_obs = self._probabilites(R)[np.arange(len(Y)), Y]
                w, D, _ = self.gestionnaire_poids_.actualiser(G, L, p_obs, D, Y)
                adaptation_precedente = True
        self.model_.load_state_dict(best[0])
        self.model_.to("cpu").eval()
        self.poids_finaux_, self.difficulte_finale_ = best[1], best[2]
        self.historique_ = pd.DataFrame(historique)
        self.meilleur_score_ = best_score
        self.temps_entrainement_ = time.perf_counter() - debut
        self.diagnostic_final_ = diag.assign(Poids_final=self.poids_finaux_,
                                            Difficulte_finale=self.difficulte_finale_)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "historique_")
        return self._probabilites(self.preprocesseur_.transform(X))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
