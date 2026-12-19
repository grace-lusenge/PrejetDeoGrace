# ARLA — Application Flask
## Développement d'un algorithme d'apprentissage adaptatif robuste

Prototype local de recherche en Python, Flask, PyTorch (CPU), HTML, CSS et JavaScript. Les fichiers de données, les checkpoints et les rapports sont stockés localement ; aucune base de données distante n'est nécessaire.

## 1. Installation sous Windows (Anaconda)

1. Décompresser le ZIP dans le dossier de votre projet. Ne pas écraser les notebooks ni leurs résultats.
2. Ouvrir **Anaconda Prompt**, dans l'environnement où PyTorch a déjà été installé (celui du notebook). Par exemple :

       cd /d "D:\grace\Projet Dea\ARLA_Flask"
       python -m pip install -r requirements.txt

   Adapter le chemin si nécessaire. PyTorch CPU déjà installé et compatible sera conservé par pip (ne pas ajouter --upgrade). Si PyTorch n'est pas installé, installer d'abord sa version CPU :

       python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

3. Démarrer :

       python app.py

   Ou double-cliquer sur LANCER_WINDOWS.bat après activation du bon environnement. Si le double-clic utilise un autre Python, préférer Anaconda Prompt.

4. Dans le navigateur, ouvrir : http://127.0.0.1:5000

   Ne pas fermer le terminal pendant l'utilisation. Ctrl+C arrête le serveur. Le serveur est destiné à la démonstration locale, non à un hébergement public.

## 2. Réutiliser votre modèle ARLA de référence

**L'archive ne contient ni données APS privées, ni checkpoint entraîné.**
Elle contient une implémentation autonome d'ARLA fondée sur la conception et le module préparés précédemment. Les nombres de vos rapports ne sont pas des prédictions embarquées. Le checkpoint du notebook est indispensable pour reproduire ses scores.

Dans le terminal, **depuis ARLA_Flask**, exécuter :

    python importer_modele.py

Le script recherche un fichier unique `modele_arla_reference_*.pt` sous le dossier parent. Si plusieurs modèles correspondent, il affiche la liste et vous demande de spécifier le chemin exact, sans en choisir un arbitrairement. On peut aussi indiquer directement le chemin du fichier :

    python importer_modele.py "D:\grace\Projet Dea\results\arla\implementation\modeles\modele_arla_reference_IDENTIFIANT.pt"

Remplacer le chemin d'exemple par le véritable fichier. Le script valide l'architecture et le prétraitement sauvegardés, puis crée `modeles/arla_reference.pt` et son fichier de métadonnées, sans modifier l'original. L'installation est volontairement limitée aux checkpoints locaux de confiance, avec `torch.load(weights_only=True)`. Aucun chargement de pickle arbitraire depuis l'interface web.

Par défaut, le seuil de décision est 0,5. Un seuil choisi sur les données de développement peut être enregistré via `--seuil VALEUR`. N'utiliser que le seuil exact associé au checkpoint sélectionné ; ne pas le déduire des valeurs arrondies d'un tableau. Le seuil optimisé sur la référence n'est pas nécessairement robuste à tous les bruits. La page de prédiction permet de modifier explicitement le seuil.

Le format de checkpoint attendu est un dictionnaire comportant `model_state_dict`, `configuration`, `variables`, `input_dim`, `num_classes`, `medianes`, `echelles`, `variables_evaluables`, `epsilon` et `clip`. Les statistiques robustes doivent être des tenseurs CPU dans ce format. Pour les checkpoints historiques sans métadonnées de classes, le mapping supposé est 0=neg, 1=pos (APS). Si le notebook final utilise un autre format ou une architecture différente, **ne pas modifier le checkpoint pour forcer sa lecture** : transmettre le code exact de la cellule de sauvegarde et le message d'erreur pour adapter le chargeur. Si nécessaire, remplacer arla_core.py par le module Python réellement exporté du notebook, à condition que son API et son format soient compatibles.

Avant de considérer l'intégration comme validée, importer un petit CSV connu du notebook et comparer ligne par ligne les scores obtenus à ceux du notebook, avec une tolérance numérique appropriée. Puis comparer les métriques au seuil identique. Un réentraînement de l'implémentation autonome peut donner des résultats différents.

## 3. Utilisation

- **Tableau de bord** : état réel des fichiers, modèles et entraînements.
- **Jeux de données** : import CSV, compatible avec le préambule du fichier APS (si présent) et les marqueurs de valeurs manquantes.
- **Analyse de qualité** : nom de la cible `class` pour APS. L'audit non supervisé décrit l'incomplétude, la couverture et le score d'atypicité après log signé et standardisation robuste. Les CSV sont exportables. Une valeur atypique peut être une observation réelle de classe minoritaire.
- **Entraînement** : sélectionner un CSV d'apprentissage contenant deux classes, définir la cible et le libellé de classe positive (`pos` ou `1` pour APS). Le code calcule l'importance des variables, les masques, la fiabilité hors pli par consensus de modèles auxiliaires, les poids adaptatifs, la perte généralisée et le réseau. Il crée une validation interne stratifiée (ou stratifiée par groupes si doublons), effectue l'arrêt anticipé et sauvegarde les résultats. Les partitions sont distinctes par empreinte de ligne. L'application prend en charge 4 threads CPU maximum.
- **Prédiction** : sélectionner le CSV à analyser et le checkpoint. Les colonnes sont alignées dans l'ordre attendu ; un champ individuel peut être manquant, mais une colonne attendue entièrement absente est refusée. Le réseau utilise les paramètres de prétraitement du checkpoint et son score positif. Pour APS, une classe prédite positive indique un risque de défaillance liée à l'APS, pas une certitude ni une prescription de maintenance. Les métriques sont calculées seulement si la cible est présente et compatible.
- **Rapports** : récupérer les CSV d'audit, prédictions, évaluations et historiques des nouveaux entraînements. Les anciens résultats des 54 scénarios, comparaisons et ablations restent dans le projet de recherche initial ; l'application ne les reconstruit pas artificiellement.

Si vous avez déjà entraîné votre meilleur modèle, passez directement à l'import du checkpoint et à la prédiction. Aucun réentraînement n'est requis pour l'inférence.

## 4. Arborescence

    ARLA_Flask/
        app.py               # Routes et logique Flask
        arla_core.py         # Moteur ARLA commenté
        data_service.py      # CSV, contrôles, analyse de qualité
        model_service.py     # Inférence PyTorch et métriques
        worker.py            # Processus d'entraînement indépendant
        importer_modele.py   # Import d'un checkpoint local
        templates/           # Pages HTML Jinja
        static/css/          # Interface graphique
        static/js/           # Suivi des entraînements
        donnees/             # Entrées CSV et métadonnées
        modeles/             # Checkpoints locaux
        resultats/           # Historique, diagnostics, journal
        exports/             # Fichiers CSV téléchargeables
        tests/               # Tests de fonctionnement
        requirements.txt
        LANCER_WINDOWS.bat
        LISEZ_MOI.md

## 5. Vérification et limitations

    python -m unittest discover -s tests -v

Les tests automatisés utilisent exclusivement de petites données synthétiques temporaires. Ils vérifient les routes Flask, l'importation, les exports CSV, les protections des formulaires, le partitionnement sans doublons et les métriques. Le test d'entraînement complet dépend de PyTorch, XGBoost et LightGBM. Les six tests ont été exécutés avec succès sur l'environnement de préparation (Linux, PyTorch 2.16.0 CPU), dont le test d'entraînement, de rechargement et de prédiction. Ils ne valident pas encore les résultats du checkpoint historique ni le lancement sur votre Windows.

Le test officiel APS doit rester séparé du développement (entraînement, arrêt anticipé et choix du seuil). Les scores softmax ne sont pas supposés calibrés. Un coût APS peut être calculé à partir de FN et FP avec les coefficients du protocole de recherche, mais il ne constitue pas un coût financier universel. Les rapports de l'application ne démontrent pas à eux seuls la supériorité d'ARLA.

L'application est un prototype local, mono-utilisateur. Elle ne possède ni comptes utilisateurs, ni chiffrement du stockage, ni orchestrateur de tâches. Sur 8 Go de RAM, fermer les programmes volumineux avant un entraînement ; les limites de fichier n'assurent pas que tout entraînement sera compatible avec votre mémoire. Ne pas utiliser l'environnement de production pour des décisions critiques. Si le serveur ou le worker est interrompu, examiner le journal de `resultats/<id>/journal.log`. Un statut actif peut être conservé après une interruption ; vérifier dans le gestionnaire des tâches qu'aucun processus worker.py n'est encore actif, puis déplacer le dossier de travail interrompu hors de resultats/ avant de relancer. Conserver ses fichiers pour le diagnostic.

Le répertoire des données et des modèles est sur votre ordinateur. Ne jamais transmettre ou publier les checkpoints et jeux de données sans autorisation.
