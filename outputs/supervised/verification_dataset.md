# Vérification du dataset supervisé

## Variables

- Variables de l'énoncé présentes (9/11) : ['d2m', 'slhf', 'ssr', 'str', 'sshf', 'u10', 'v10', 'sp', 'tp']
- Variables de l'énoncé absentes : ['ro', 'e']
  - `ro` : quasi constante (96 % < 0.01 mm/j), information portée par tp (Spearman 0.98)
  - `e` : même grandeur que slhf (Pearson 1.0000, rapport constant)
- Features hors énoncé : ['wind10_speed'] (feature dérivée de u10 et v10, cours 05)
- Mois : encodé par `month_sin` et `month_cos` (encodage cyclique) ; Année : `year`
- Features utilisées par les modèles (13) : ['d2m', 'slhf', 'ssr', 'str', 'sshf', 'u10', 'v10', 'sp', 'tp', 'wind10_speed', 'month_sin', 'month_cos', 'year']

- [OK] toute variable de l'énoncé absente a une justification dans le notebook 03
## Contrôles

- [OK] aucune colonne d'identifiant, de coordonnée ou de cible parmi les features
- [OK] la température du mois courant (t2m) n'est pas une feature, conformément à l'énoncé
- [OK] Train : toutes les colonnes attendues sont présentes
- [OK] Train : aucune valeur manquante
- [OK] Train : aucun doublon (cellule, mois)
- [OK] Train : la cible est bien celle du mois suivant
- [OK] Train : trois classes (énoncé : trois intervalles de même largeur)
- [OK] Test : toutes les colonnes attendues sont présentes
- [OK] Test : aucune valeur manquante
- [OK] Test : aucun doublon (cellule, mois)
- [OK] Test : la cible est bien celle du mois suivant
- [OK] Test : trois classes (énoncé : trois intervalles de même largeur)
- [OK] intervalles de même largeur (13.41 °C), bornes calculées sur le Train
- [OK] les classes du Train correspondent aux bornes enregistrées
- [OK] split chronologique : tout le Train précède le Test
- [OK] mêmes cellules de la grille dans le Train et le Test
- [OK] features standardisées avec les paramètres du Train

## Répartition des classes

| classe | Train (n) | Train (%) | Test (n) | Test (%) |
|---|---|---|---|---|
| Froid | 102139 | 17.60 | 27308 | 15.26 |
| Modere | 251697 | 43.37 | 75632 | 42.25 |
| Chaud | 226532 | 39.03 | 76052 | 42.49 |

Période : Train 2015-02 → 2023-12 (580,368 lignes) ; Test 2024-01 → 2026-09 (178,992 lignes).
