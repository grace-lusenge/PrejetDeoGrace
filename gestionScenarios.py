
# ==========================================================
# MODULE DE GESTION DES SCENARIOS EXPERIMENTAUX
# PROJET DE RECHERCHE ARLA
# ==========================================================

import numpy as np
import pandas as pd

from pathlib import Path


class GestionnaireScenarios:

    # ------------------------------------------------------
    # INITIALISATION
    # ------------------------------------------------------

    def __init__(self, dossier_projet):

        self.projet = Path(dossier_projet)

        self.simulations = (
            self.projet / "results" / "simulations"
        )

        self.reference = (
            self.simulations / "reference"
        )

        # Charger le catalogue
        self.catalogue = pd.read_csv(

            self.simulations / "catalogue_scenarios.csv",

            keep_default_na=False
        )

        # Charger les données originales d'apprentissage
        donnees = pd.read_csv(

            self.reference / "apprentissage_reference.csv",

            index_col="Index_original",

            float_precision="round_trip"
        )

        # Séparer les caractéristiques et les classes
        self.X = donnees.drop(
            columns=["class"]
        ).astype(float)

        self.y = donnees["class"].astype(int)

        # Vérifier l'ordre des observations
        indices = np.load(
            self.reference / "indices_fit.npy"
        )

        assert np.array_equal(
            self.X.index.to_numpy(),
            indices
        )

    # ------------------------------------------------------
    # LISTER LES SCENARIOS
    # ------------------------------------------------------

    def lister(self, famille=None):

        if famille is None:

            return self.catalogue.copy()

        return self.catalogue.loc[

            self.catalogue["Famille"] == famille

        ].copy()

    # ------------------------------------------------------
    # CHARGER UNE PARTITION DE REFERENCE
    # ------------------------------------------------------

    def charger_partition(self, nom):

        partitions = {

            "apprentissage": "apprentissage_reference.csv",

            "validation": "validation_reference.csv",

            "test": "test_reference.csv"
        }

        if nom not in partitions:

            raise ValueError("Partition inconnue.")

        donnees = pd.read_csv(

            self.reference / partitions[nom],

            index_col="Index_original",

            float_precision="round_trip"
        )

        X = donnees.drop(columns=["class"])

        y = donnees["class"].astype(int)

        return X, y

    # ------------------------------------------------------
    # CHARGER UN SCENARIO
    # ------------------------------------------------------

    def charger(self, nom):

        # Rechercher le scénario
        selection = self.catalogue.loc[

            self.catalogue["Scenario"] == nom
        ]

        if selection.empty:

            raise ValueError(
                f"Scenario introuvable : {nom}"
            )

        informations = selection.iloc[0]

        famille = informations["Famille"]

        # Créer des copies indépendantes
        X = self.X.copy()

        y = self.y.copy()

        # Retourner les données originales
        if famille == "reference":

            return X, y

        # Localiser le fichier expérimental
        fichier = (
            self.simulations / informations["Fichier"]
        )

        valeurs = X.to_numpy(
            dtype=float,
            copy=True
        )

        # Charger les modifications
        with np.load(fichier, allow_pickle=False) as donnees:

            # Vérifier les dimensions lorsqu'elles existent
            if "dimensions" in donnees.files:

                assert tuple(
                    donnees["dimensions"]
                ) == X.shape

            # Vérifier les identifiants lorsqu'ils existent
            if "indices" in donnees.files:

                assert np.array_equal(
                    donnees["indices"],
                    X.index.to_numpy()
                )

            if "noms_colonnes" in donnees.files:

                assert np.array_equal(
                    donnees["noms_colonnes"],
                    X.columns.to_numpy(dtype=str)
                )

            # ----------------------------------------------
            # INCOMPLETUDE
            # ----------------------------------------------

            if famille == "incompletude":

                masque = donnees["masque"]

                assert masque.shape == X.shape

                valeurs[masque] = np.nan

            # ----------------------------------------------
            # BRUIT NUMERIQUE
            # ----------------------------------------------

            elif famille == "bruit_numerique":

                valeurs[
                    donnees["lignes"],
                    donnees["colonnes"]
                ] = donnees["valeurs"]

            # ----------------------------------------------
            # BRUIT SUR LES ETIQUETTES
            # ----------------------------------------------

            elif famille == "bruit_etiquettes":

                etiquettes = donnees["etiquettes"]

                assert len(etiquettes) == len(X)

                y = pd.Series(
                    etiquettes,
                    index=X.index,
                    name="class"
                )

            # ----------------------------------------------
            # PERTURBATIONS COMBINEES
            # ----------------------------------------------

            elif famille == "combines":

                valeurs[
                    donnees["lignes"],
                    donnees["colonnes"]
                ] = donnees["valeurs"]

                valeurs[
                    donnees["masque_manquant"]
                ] = np.nan

                etiquettes = donnees["etiquettes"]

                assert len(etiquettes) == len(X)

                y = pd.Series(
                    etiquettes,
                    index=X.index,
                    name="class"
                )

            else:

                raise ValueError(
                    "Famille de perturbation inconnue."
                )

        # Reconstruire le DataFrame
        X = pd.DataFrame(

            valeurs,

            index=self.X.index,

            columns=self.X.columns
        )

        return X, y
