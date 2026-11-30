# Projet de fouille de données climatiques — Algérie

Une version organisée et reproductible du projet ERA5. Applique les concepts appropriés des cours de données et d'analyse exploratoire, puis le nettoyage, le prétraitement et la réduction des données, la prévision temporelle et le regroupement climatique.

## Commencer ici

1. Décompressez le projet et ouvrez le terminal dans le dossier `Climate_Data_Mining`.
2. Créez un environnement Python et installez les dépendances :

   ```bash
   python -m venv .venv
   # Linux/macOS: source .venv/bin/activate
   # Windows PowerShell: .venv\\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. Lancez JupyterLab depuis le dossier du projet :

   ```bash
   jupyter lab
   ```

4. Exécutez les notebooks dans l'ordre `01`, `02`, `03`, `04`, puis `05`. La plupart des notebooks reconstruisent les résultats à partir des données brutes, donc les fichiers `data/raw/` doivent être présents.

## Structure du projet

```text
Climate_Data_Mining/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                         # ERA5 original et frontières de l'Algérie
│   ├── processed/                   # Résultats reconstruits par les notebooks
│   └── archive/as_received/         # Sorties de la version reçue, conservées pour vérification
├── notebooks/
│   ├── 01_data_inventory_and_mask.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_cleaning_preprocessing_reduction.ipynb
│   ├── 04_supervised_month_ahead_forecast.ipynb
│   └── 05_unsupervised_climate_zones.ipynb
├── src/climate_utils.py             # Fonctions communes pour réduire la répétition du code
├── src/train_supervised.py          # Étape 04 : déséquilibre des classes × kNN, SVM, RF
└── outputs/supervised/              # Tableaux et figures produits par train_supervised.py
```

## Les notebooks et ce qu'ils apprennent

- **01 — Inventaire des données et masque géographique :** Types de données, enregistrements et attributs, dimensions NetCDF, unités et dates, frontières de l'Algérie, masque de grille, réduction spatiale 2×2. La sortie réduite est sauvegardée sous `data/processed/era5_algeria_masked_2x2.nc`.
- **02 — Analyse exploratoire des données :** Statistiques de tendance centrale et de dispersion, distributions et valeurs extrêmes, changement de température et saisonnalité, classification en catégories pour illustration, matrice de corrélation et carte thermique. La moyenne régionale est pondérée approximativement par `cos(latitude)` au lieu de donner à chaque cellule un poids surfacique égal.
- **03 — Nettoyage, prétraitement et réduction :** Vérification de la qualité et valeurs manquantes, distinction entre cellules hors limites et données manquantes, conversion des unités, dérivation de la vitesse du vent, documentation des valeurs extrêmes au lieu de supprimer les phénomènes climatiques réels, agrégation spatiale, normalisation et ACP exploratoire.
- **04 — Apprentissage supervisé :** Prévision de référence de la température régionale du mois suivant en utilisant des décalages temporels, comparaison de la persistance saisonnière, Ridge et forêt aléatoire. La division est temporelle, pas aléatoire, avec un écart d'un mois illustratif pour réduire les risques de fuite.
- **05 — Apprentissage non supervisé :** Regroupement des cellules selon leur empreinte climatique mensuelle, normalisation des caractéristiques et ACP pour la visualisation, comparaison de plusieurs nombres de clusters. Les résultats sont exploratoires et ne constituent pas une classification officielle des zones climatiques.

## Étape 04 — Déséquilibre des classes et modèles supervisés (`src/train_supervised.py`)

Cette étape est un script Python séparé des notebooks. Il lit les fichiers exportés par le notebook 03 (`data/supervised/`) et écrit dans `outputs/supervised/`. Depuis la racine du projet :

```bash
python src/train_supervised.py
```

- **Vérification du dataset :** le script contrôle d'abord les features par rapport à l'énoncé, l'absence de fuite (aucune coordonnée, aucun identifiant, aucune cible parmi les features), les valeurs manquantes, les doublons, la cible au mois M+1, les trois classes equal-width et le split chronologique. Le compte rendu est dans `outputs/supervised/verification_dataset.md`.
- **Méthodes de rééquilibrage :** aucune (référence), Random Undersampling, Tomek Links, Random Oversampling, SMOTE, ADASYN, et deux combinaisons (SMOTE + Tomek Links ; SMOTE + Random Undersampling vers l'effectif médian).
- **Modèles :** kNN, SVM (noyau RBF) et Random Forest, avec des hyperparamètres fixes pour que seule la méthode de rééquilibrage change d'une expérience à l'autre.
- **Pas de fuite de données :** le Train est découpé chronologiquement en Apprentissage (mois cibles avant 2023-01) et Validation (2023). Le rééquilibrage est appliqué uniquement à l'Apprentissage ; la Validation et le Test gardent leur distribution réelle.
- **Échantillonnage :** un échantillon stratifié de 60 000 lignes de l'Apprentissage est utilisé pour toutes les expériences (cours 04, numerosity reduction), car le SVM à noyau n'est pas entraînable sur 515 000 lignes. Les proportions de classes sont conservées.
- **Métriques (cours 07) :** matrice de confusion, accuracy, précision, rappel, spécificité, F1 et MCC, par classe et en moyenne macro. La méthode est choisie sur la Validation ; le Test sert à la mesure finale.
- **Surapprentissage :** l'écart de F1 macro entre l'Apprentissage et la Validation est calculé pour chaque expérience (`ecart_surapprentissage.csv`, `fig5_surapprentissage.png`).

**Résultats obtenus (échantillon de 60 000 lignes, graine 42) :**

| Modèle | Méthode | F1 macro Validation | F1 macro Test | Rappel Froid Test | Précision Froid Test |
|---|---|---|---|---|---|
| kNN | Aucune | 0.825 | 0.802 | 0.726 | 0.701 |
| kNN | Random Undersampling | 0.834 | 0.791 | 0.812 | 0.621 |
| SVM | Aucune | 0.835 | 0.806 | 0.733 | 0.810 |
| SVM | Random Undersampling | 0.858 | 0.830 | 0.779 | 0.770 |
| Random Forest | Aucune | 0.880 | 0.870 | 0.848 | 0.787 |
| Random Forest | ADASYN | 0.895 | 0.862 | 0.893 | 0.727 |

Toutes les méthodes qui équilibrent les classes augmentent le rappel de la classe Froid et diminuent sa précision. Le gain net est clair pour le SVM (Validation et Test). Pour le kNN et le Random Forest, le gain observé sur la Validation ne se retrouve pas sur le Test. Tomek Links retire moins de 1 % des lignes et ne change presque rien. Les tableaux complets sont dans `outputs/supervised/resultats_complets.csv`.

## Données et notes scientifiques

- Le fichier brut est `data/raw/era5_algeria_raw.nc`, et les frontières de l'Algérie sont dans `data/raw/dz.json`.
- Dimensions enregistrées dans la source : 141 pas de temps mensuels de janvier 2015 à septembre 2026, et 191 latitudes × 211 longitudes, avec 12 variables climatiques. Les notebooks vérifient cela lors de l'exécution et ne le supposent pas silencieusement.
- Le masque sélectionne les cellules dont les centres sont à l'intérieur du polygone de l'Algérie selon `contains` strict ; les cellules dont les centres se trouvent sur la frontière sont exclues. Certaines cellules du bord de la grille peuvent être à l'intérieur du polygone mais sans valeurs ERA5, elles sont donc examinées séparément et ne sont pas traitées automatiquement comme des données climatiques manquantes.
- La conversion de la température de Kelvin en Celsius et des précipitations/ruissellement de mètres en millimètres est appliquée uniquement dans la version d'analyse, et ne modifie pas le fichier brut. Les unités des flux d'énergie ne sont pas réinterprétées sans connaître les paramètres de téléchargement et la période d'agrégation dans les données source.
- L'agrégation 2×2 pour réduire la taille de la grille est uniquement pour la visualisation ; les notebooks ne l'utilisent pas automatiquement à la place de la résolution originale pour la prévision.
- La page du cours traitant de ChiMerge était incomplète, donc aucun algorithme ChiMerge non documenté n'a été créé. L'idée du binning apparaît à travers des catégories descriptives claires.
- Les fichiers précédents `era5_algeria_as_received.nc` et `era5_algeria_reduced_4x4_as_received_legacy.nc` sont conservés tels qu'ils ont été reçus dans `data/archive/as_received/`, et ne sont pas des entrées des nouveaux notebooks ; leurs sorties étaient incohérentes avec ce que le code ancien enregistrait. Le fichier 4×4 archivé est conservé uniquement pour vérification ; le chemin actif et ses nouveaux fichiers sont 2×2.

## Note d'évaluation

La prévision ici est un exemple éducatif pour une petite série temporelle régionale, et non un système opérationnel ou une affirmation de prévisions climatiques à long terme. Aucune division aléatoire entre les mois ou les cellules de grille adjacentes n'est utilisée ; cela pourrait fuir des informations temporelles ou spatiales et donner une performance optimiste. Vérifiez également le registre de qualité de la source, les limites des données ERA5, et le type d'agrégation temporelle avant d'interpréter les valeurs comme des moyennes mensuelles ou des totaux mensuels.
