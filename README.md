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
4. Exécuter les notebooks **dans l'ordre** : 01 → 02 → … → 08. Chaque notebook lit les fichiers écrits par le précédent.

Les fichiers `data/raw/era5_algeria_raw.nc` (ERA5-Land) et `data/raw/dz.json` (frontière de l'Algérie) doivent être présents.

**Durée.** Les notebooks 01, 02, 03 et 05 prennent quelques minutes, 06 environ 15 minutes, 07 et 08 moins d'une minute chacun. Les notebooks 06 à 08 lisent les résultats déjà enregistrés : ils ne relancent ni 04 ni 05. Le notebook 04 utilise tout le dataset et dure **plusieurs heures** (la comparaison des méthodes de rééquilibrage seule prend ≈ 2 h 20). Pour vérifier qu'il tourne en quelques minutes : `QUICK_TEST = True` dans sa cellule de configuration (résultats alors non interprétables).

## Structure

```text
Climate_Data_Mining/
├── README.md
├── requirements.txt
├── src/clustering_utils.py       # algorithmes, métriques et cartes des notebooks 06 et 07
├── src/climate_utils.py          # fonctions communes (unités, masque, moyenne régionale, correction 2022-2024, outliers)
├── notebooks/
│   ├── 01_data_inventory_and_mask.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_supervised_learning.ipynb
│   ├── 05_unsupervised_learning.ipynb          # features + premiers essais (k = 2, 2015 et 2025)
│   ├── 06_clustering_comparison.ipynb          # réglage et comparaison des 4 algorithmes, avec et sans ACP
│   ├── 07_clustering_evolution.ipynb           # K-Means (k = 6) sur 2015-2025, évolution des zones
│   ├── 08_report_figures_and_baselines.ipynb   # prédicteurs naïfs et figures du rapport
│   └── _archive/                               # anciennes copies du notebook 05
├── data/
│   ├── raw/                       # données d'origine (jamais modifiées)
│   ├── processed/                 # grille réduite 2×2 (notebook 01)
│   ├── supervised/                # Train / Test standardisés + paramètres (notebook 03)
│   └── unsupervised/              # instances et affectations aux clusters (notebook 05)
├── outputs/
│   ├── unsupervised/              # notebook 05
│   ├── clustering_comparison/     # notebook 06
│   ├── clustering_evolution/      # notebook 07
│   └── report_figures/            # notebook 08
└── report/                        # rapport : report.pdf, report.tex, build_tables.py
```

## Contenu des notebooks

- **01 — Inventaire et masque.** Dimensions, variables, unités et dates du fichier ; masque de l'Algérie (centre de cellule strictement dans le polygone) ; réduction de la résolution par un **facteur 4** (moyenne de blocs 2 × 2, consigne de l'énoncé) → `data/processed/era5_algeria_masked_2x2_v2.nc`.
- **02 — Analyse exploratoire (cours 03-04).** Valeurs manquantes et uniques, faible variance, statistiques de tendance centrale et de dispersion, histogrammes, boxplots, outliers (IQR et Z-score), séries temporelles, Q-Q plot 2022 / 2024, test de normalité puis matrice de corrélation (Spearman, car aucune variable n'est normale), cartes.
- **03 — Prétraitement (cours 04-05).** Correction de l'artefact ERA5-Land (variables accumulées divisées par ≈ 2 de 2022-09 à 2024-02, documenté par l'ECMWF) ; contrôles physiques ; outliers conservés (phénomènes climatiques réels) ; instance = cellule × mois M, cible = t2m du mois M+1 ; **split chronologique** (Train : mois cibles < 2024-01, Test : ≥ 2024-01) ; sélection des features (`e` et `ro` retirées, justifications dans le notebook) ; log signé pour `slhf` et `tp` ; encodage cyclique du mois ; **3 classes equal-width** (Froid / Modéré / Chaud, bornes calculées sur le Train) ; standardisation ajustée sur le Train.
- **04 — Apprentissage supervisé (cours 06-07).** Train découpé en Apprentissage (mois cibles < 2023) et Validation (2023) ; rééquilibrage modéré de 10 à 30 % appliqué à l'Apprentissage uniquement (méthode retenue : SMOTE + Random Undersampling 30 %) ; kNN et SVM sur sous-échantillons stratifiés répétés 5 fois (moyenne ± écart-type) ; Random Forest et AdaBoost sur tout l'Apprentissage ; hard voting, soft voting et AdaBoost (aussi codés à la main et comparés à scikit-learn) ; métriques du cours 07 (matrice de confusion, accuracy, précision, rappel, spécificité, F1, MCC). Le Test n'est utilisé qu'une fois, à la fin.
- **05 — Clustering, premiers essais (cours 08-09).** Instance = cellule × année : 12 valeurs mensuelles de `t2m` et de `str` + 13 features de tendance (moyennes, amplitudes, anomalies par rapport à 2015-2021, pente de t2m) ; standardisation et ACP (95 % de variance) ; K-Means avec et sans ACP, AGNES (Ward) ; choix de k (coude, silhouette, Davies-Bouldin, Calinski-Harabasz, dendrogramme) ; métriques internes du cours 09 (WCSS, silhouette, DB, CH, Dunn) ; cartes, profils et évolution des clusters entre 2015 et 2025.

- **06 — Comparaison des 4 algorithmes** (K-Means, AGNES, DBSCAN, AutoEncoder-KMeans) réglés sur 2015 et 2025, avec et sans ACP ; indices internes dans un espace commun, stabilité, cohérence spatiale et variables externes ; choix de l'algorithme.
- **07 — Évolution 2015-2025** : K-Means refait chaque année puis zones de référence figées ; tendances, robustesse.
- **08 — Figures du rapport** et prédicteurs naïfs ; relit les résultats enregistrés du notebook 04 sans réentraîner de modèle.

## Résultats de la dernière exécution (notebook 04, F1 macro)

| Modèle | Validation | Test |
|---|---|---|
| kNN réglé (5 sous-échantillons) | 0.866 ± 0.002 | 0.851 ± 0.002 |
| SVM réglé (5 sous-échantillons) | 0.872 ± 0.003 | 0.857 ± 0.003 |
| Random Forest (réglé) | 0.900 | 0.866 |
| AdaBoost (réglé) | 0.885 | 0.868 |
| Hard voting (kNN + SVM + RF) | 0.888 ± 0.002 | 0.862 ± 0.002 |
| Soft voting (kNN + SVM + RF) | 0.884 ± 0.001 | 0.864 ± 0.002 |

Prédicteurs naïfs (notebook 08, F1 macro Test) : persistance 0.724, classe la plus fréquente du mois 0.768, climatologie locale de la cellule 0.922.

Clustering (notebooks 06 et 07) :

- **Algorithme retenu : K-Means, k = 6, sans ACP** (silhouette 0,31, BSS/TSS 74 %, stabilité 0,99). DBSCAN a la meilleure silhouette (0,52), mais met près de 90 % des cellules dans un seul cluster.
- Les 6 zones sont stables (74 % des cellules dans la même zone les 11 années), mais leur climat se réchauffe : environ +0,17 °C/an au nord, +0,10 °C/an en moyenne nationale.
- Avec des zones figées sur 2015-2021, la zone la plus chaude passe de 26 % (2015-2019) à 31 % (2020-2025) du pays.
- La partition k = 2 du notebook 05 n'est pas fiable d'une année à l'autre (cluster froid : 15 à 35 % des cellules) : ne pas interpréter son évolution 2015 → 2025.

## Méthodes complémentaires (et pourquoi)

- **SMOTE, ADASYN, Random Under/Oversampling** (`imbalanced-learn`) : traitement du déséquilibre des classes demandé par l'enseignante.
- **Bayesian Optimization** (`scikit-optimize`) pour Random Forest et AdaBoost : un entraînement sur tout l'Apprentissage dure plusieurs minutes, une grille complète serait trop longue. Le choix se fait toujours sur la Validation.
- **Calibration de Platt** (régression logistique sur les scores du SVM) : le soft voting a besoin de probabilités et `SVC` n'en donne pas directement.
- **DBCV** (notebook 06) : indice fondé sur la densité, pour juger DBSCAN autrement qu'avec la silhouette.
- **ARI / NMI** (notebooks 05 à 07) : uniquement pour mesurer l'accord entre deux partitions ; ils ne changent ni les clusters ni le choix de k.

## Écarts avec l'énoncé à signaler dans le rapport

- Les features supervisées suivent l'énoncé, sauf `e` (identique à `slhf`) et `ro` (quasi constante, portée par `tp`), retirées avec justification, et `wind10_speed` ajoutée (dérivée de `u10` et `v10`).

## Notes sur les données

- 141 mois (janvier 2015 → septembre 2026), grille 191 × 211 points, 12 variables. Les mois 2026-08 et 2026-09 sont en version préliminaire ERA5T (`expver = 0005`).
- Conversions appliquées dans l'analyse uniquement (le fichier brut n'est jamais modifié) : K → °C, J/m² par jour → W/m², m par jour → mm/j, Pa → hPa.
- Aucune division aléatoire entre mois n'est utilisée pour l'évaluation : elle ferait fuiter de l'information temporelle et donnerait des scores trop optimistes.
