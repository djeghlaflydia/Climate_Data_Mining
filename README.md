# Projet de fouille de données climatiques — Algérie (ERA5-Land, 2015 → 2026)

Projet de Data Mining (USTHB, M2 SII 2026/2027). Données mensuelles ERA5-Land sur l'Algérie : analyse exploratoire, prétraitement, prédiction de la classe de température à 2 m du mois suivant (apprentissage supervisé) et regroupement des cellules de la grille (clustering).

## Installation et exécution

1. Ouvrir un terminal dans le dossier `Climate_Data_Mining`.
2. Créer un environnement Python et installer les dépendances :

   ```bash
   python -m venv .venv
   # Linux/macOS : source .venv/bin/activate
   # Windows PowerShell : .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. Lancer `jupyter lab` depuis le dossier du projet (ou depuis `notebooks/`).
4. Exécuter les notebooks **dans l'ordre** : 01 → 02 → 03 → 04 → 05. Chaque notebook lit les fichiers écrits par le précédent.

Les fichiers `data/raw/era5_algeria_raw.nc` (ERA5-Land) et `data/raw/dz.json` (frontière de l'Algérie) doivent être présents.

**Durée.** Les notebooks 01, 02, 03 et 05 prennent quelques minutes. Le notebook 04 utilise tout le dataset et dure **plusieurs heures** (la comparaison des méthodes de rééquilibrage seule prend ≈ 2 h 20). Pour vérifier qu'il tourne en quelques minutes : `QUICK_TEST = True` dans sa cellule de configuration (résultats alors non interprétables).

## Structure

```text
Climate_Data_Mining/
├── README.md
├── requirements.txt
├── src/climate_utils.py          # fonctions communes (unités, masque, moyenne régionale, correction 2022-2024, outliers)
├── notebooks/
│   ├── 01_data_inventory_and_mask.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_supervised_learning.ipynb
│   └── 05_unsupervised_learning.ipynb
├── data/
│   ├── raw/                       # données d'origine (jamais modifiées)
│   ├── processed/                 # grille réduite 2×2 (notebook 01)
│   ├── supervised/                # Train / Test standardisés + paramètres (notebook 03)
│   └── unsupervised/              # instances et affectations aux clusters (notebook 05)
└── outputs/unsupervised/          # figures et tableaux du clustering (notebook 05)
```

## Contenu des notebooks

- **01 — Inventaire et masque.** Dimensions, variables, unités et dates du fichier ; masque de l'Algérie (centre de cellule strictement dans le polygone) ; réduction de la résolution par un **facteur 4** (moyenne de blocs 2 × 2, consigne de l'énoncé) → `data/processed/era5_algeria_masked_2x2_v2.nc`.
- **02 — Analyse exploratoire (cours 03-04).** Valeurs manquantes et uniques, faible variance, statistiques de tendance centrale et de dispersion, histogrammes, boxplots, outliers (IQR et Z-score), séries temporelles, Q-Q plot 2022 / 2024, test de normalité puis matrice de corrélation (Spearman, car aucune variable n'est normale), cartes.
- **03 — Prétraitement (cours 04-05).** Correction de l'artefact ERA5-Land (variables accumulées divisées par ≈ 2 de 2022-09 à 2024-02, documenté par l'ECMWF) ; contrôles physiques ; outliers conservés (phénomènes climatiques réels) ; instance = cellule × mois M, cible = t2m du mois M+1 ; **split chronologique** (Train : mois cibles < 2024-01, Test : ≥ 2024-01) ; sélection des features (`e` et `ro` retirées, justifications dans le notebook) ; log signé pour `slhf` et `tp` ; encodage cyclique du mois ; **3 classes equal-width** (Froid / Modéré / Chaud, bornes calculées sur le Train) ; standardisation ajustée sur le Train.
- **04 — Apprentissage supervisé (cours 06-07).** Train découpé en Apprentissage (mois cibles < 2023) et Validation (2023) ; rééquilibrage modéré de 10 à 30 % appliqué à l'Apprentissage uniquement (méthode retenue : SMOTE + Random Undersampling 30 %) ; kNN et SVM sur sous-échantillons stratifiés répétés 5 fois (moyenne ± écart-type) ; Random Forest et AdaBoost sur tout l'Apprentissage ; hard voting, soft voting et AdaBoost (aussi codés à la main et comparés à scikit-learn) ; métriques du cours 07 (matrice de confusion, accuracy, précision, rappel, spécificité, F1, MCC). Le Test n'est utilisé qu'une fois, à la fin.
- **05 — Clustering (cours 08-09).** Instance = cellule × année : 12 valeurs mensuelles de `t2m` et de `str` + 13 features de tendance (moyennes, amplitudes, anomalies par rapport à 2015-2021, pente de t2m) ; standardisation et ACP (95 % de variance) ; K-Means avec et sans ACP, AGNES (Ward) ; choix de k (coude, silhouette, Davies-Bouldin, Calinski-Harabasz, dendrogramme) ; métriques internes du cours 09 (WCSS, silhouette, DB, CH, Dunn) ; cartes, profils et évolution des clusters entre 2015 et 2025.

## Résultats de la dernière exécution (notebook 04, F1 macro)

| Modèle | Validation | Test |
|---|---|---|
| kNN réglé (5 sous-échantillons) | 0.866 ± 0.002 | 0.851 ± 0.002 |
| SVM réglé (5 sous-échantillons) | 0.872 ± 0.003 | 0.857 ± 0.003 |
| Random Forest (réglé) | 0.900 | 0.866 |
| AdaBoost (réglé) | 0.885 | 0.868 |
| Hard voting (kNN + SVM + RF) | 0.888 ± 0.002 | 0.862 ± 0.002 |
| Soft voting (kNN + SVM + RF) | 0.884 ± 0.001 | 0.864 ± 0.002 |

Clustering (notebook 05) : k = 2 retenu par la silhouette (nord tempéré / sud saharien) ; silhouette 0,48 (2015) et 0,38 (2025) pour K-Means sans ACP ; l'ACP conserve presque la même partition.

## Méthodes utilisées en dehors des cours (et pourquoi)

- **SMOTE, ADASYN, Random Under/Oversampling** (`imbalanced-learn`) : traitement du déséquilibre des classes demandé par l'enseignante.
- **Bayesian Optimization** (`scikit-optimize`) pour Random Forest et AdaBoost : un entraînement sur tout l'Apprentissage dure plusieurs minutes, une grille complète serait trop longue. Le choix se fait toujours sur la Validation.
- **Calibration de Platt** (régression logistique sur les scores du SVM) : le soft voting a besoin de probabilités et `SVC` n'en donne pas directement.
- **ARI / NMI** (notebook 05) : uniquement pour mesurer l'accord entre deux partitions ; ils ne changent ni les clusters ni le choix de k.

## Écarts avec l'énoncé à signaler dans le rapport

- L'énoncé cite K-Means, DBSCAN, AGNES et AutoEncoder-KMeans sur chaque année ; le notebook 05 suit la consigne du TP (2 algorithmes, 1 ou 2 années : K-Means avec / sans ACP et AGNES, années 2015 et 2025).
- Les features supervisées suivent l'énoncé, sauf `e` (identique à `slhf`) et `ro` (quasi constante, portée par `tp`), retirées avec justification, et `wind10_speed` ajoutée (dérivée de `u10` et `v10`).
- Le rapport doit contenir une référence de 1996, par exemple : Ester, M., Kriegel, H.-P., Sander, J., Xu, X. (1996). *A density-based algorithm for discovering clusters in large spatial databases with noise* (DBSCAN), KDD-96.

## Notes sur les données

- 141 mois (janvier 2015 → septembre 2026), grille 191 × 211 points, 12 variables. Les mois 2026-08 et 2026-09 sont en version préliminaire ERA5T (`expver = 0005`).
- Conversions appliquées dans l'analyse uniquement (le fichier brut n'est jamais modifié) : K → °C, J/m² par jour → W/m², m par jour → mm/j, Pa → hPa.
- Aucune division aléatoire entre mois n'est utilisée pour l'évaluation : elle ferait fuiter de l'information temporelle et donnerait des scores trop optimistes.
