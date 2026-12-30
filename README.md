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
```

## Contenu des notebooks

- **01 — Inventaire et masque.** Dimensions, variables, unités et dates du fichier ; masque de l'Algérie (centre de cellule strictement dans le polygone) ; réduction de la résolution par un **facteur 4** (moyenne de blocs 2 × 2, consigne de l'énoncé) → `data/processed/era5_algeria_masked_2x2_v2.nc`.
- **02 — Analyse exploratoire (cours 03-04).** Valeurs manquantes et uniques, faible variance, statistiques de tendance centrale et de dispersion, histogrammes, boxplots, outliers (IQR et Z-score), séries temporelles, Q-Q plot 2022 / 2024, test de normalité puis matrice de corrélation (Spearman, car aucune variable n'est normale), cartes.
- **03 — Prétraitement (cours 04-05).** Correction de l'artefact ERA5-Land (variables accumulées divisées par ≈ 2 de 2022-09 à 2024-02, documenté par l'ECMWF) ; contrôles physiques ; outliers conservés (phénomènes climatiques réels) ; instance = cellule × mois M, cible = t2m du mois M+1 ; **split chronologique** (Train : mois cibles < 2024-01, Test : ≥ 2024-01) ; sélection des features (`e` et `ro` retirées, justifications dans le notebook) ; log signé pour `slhf` et `tp` ; encodage cyclique du mois ; **3 classes equal-width** (Froid / Modéré / Chaud, bornes calculées sur le Train) ; standardisation ajustée sur le Train.
- **04 — Apprentissage supervisé (cours 06-07).** Train découpé en Apprentissage (mois cibles < 2023) et Validation (2023) ; rééquilibrage modéré de 10 à 30 % appliqué à l'Apprentissage uniquement (méthode retenue : SMOTE + Random Undersampling 30 %) ; kNN et SVM sur sous-échantillons stratifiés répétés 5 fois (moyenne ± écart-type) ; Random Forest et AdaBoost sur tout l'Apprentissage ; hard voting, soft voting et AdaBoost (aussi codés à la main et comparés à scikit-learn) ; métriques du cours 07 (matrice de confusion, accuracy, précision, rappel, spécificité, F1, MCC). Le Test n'est utilisé qu'une fois, à la fin.
- **05 — Clustering, premiers essais (cours 08-09).** Instance = cellule × année : 12 valeurs mensuelles de `t2m` et de `str` + 13 features de tendance (moyennes, amplitudes, anomalies par rapport à 2015-2021, pente de t2m) ; standardisation et ACP (95 % de variance) ; K-Means avec et sans ACP, AGNES (Ward) ; choix de k (coude, silhouette, Davies-Bouldin, Calinski-Harabasz, dendrogramme) ; métriques internes du cours 09 (WCSS, silhouette, DB, CH, Dunn) ; cartes, profils et évolution des clusters entre 2015 et 2025.

- **06 — Comparaison des 4 algorithmes** (K-Means, AGNES, DBSCAN, AutoEncoder-KMeans) réglés sur 2015 et 2025, avec et sans ACP ; indices internes dans un espace commun, stabilité, cohérence spatiale et variables externes ; choix de l'algorithme.
- **07 — Évolution 2015-2025** : K-Means refait chaque année puis zones de référence figées ; tendances, robustesse.

