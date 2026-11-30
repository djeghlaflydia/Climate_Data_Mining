"""04 — Apprentissage supervisé : traitement du déséquilibre des classes.

Étape demandée : étudier l'effet des méthodes de rééquilibrage sur kNN, SVM et
Random Forest, la classe « Froid » étant minoritaire (17,6 % du Train).

Ce script est séparé du reste du projet : il lit uniquement les fichiers exportés
par le notebook 03 (`data/supervised/`) et écrit ses résultats dans
`outputs/supervised/`. Il ne modifie aucune donnée existante.

Protocole (identique pour toutes les expériences, pour une comparaison équitable) :
  1. Vérification du dataset par rapport à l'énoncé et au notebook 03.
  2. Découpage chronologique du Train en Apprentissage / Validation (cours 07 :
     validation = choix de la méthode ; test = mesure finale, utilisé une seule fois).
  3. Échantillonnage stratifié de l'Apprentissage (cours 04, numerosity reduction) :
     les proportions de classes, donc le déséquilibre, sont conservées.
  4. Pour chaque méthode de rééquilibrage : rééchantillonnage de l'Apprentissage
     UNIQUEMENT, puis entraînement de kNN, SVM et RF avec des hyperparamètres fixes.
  5. Évaluation sur l'Apprentissage d'origine, la Validation et le Test (jamais
     rééchantillonnés) avec les métriques du cours 07.

Exécution, depuis la racine du projet :
    python src/train_supervised.py
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import ADASYN, SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler, TomekLinks
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, matthews_corrcoef
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning)
plt.style.use("seaborn-v0_8-whitegrid")  # même style que les notebooks 02 et 03

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
SEED = 42
VAL_START = pd.Timestamp("2023-01-01")  # Validation = 12 derniers mois cibles du Train (un cycle saisonnier complet)
N_SAMPLE = 60_000                       # taille de l'échantillon stratifié d'apprentissage
MINORITY = 0                            # classe « Froid »
CLASS_LABELS = ["Froid", "Modere", "Chaud"]
COLORS = {"Froid": "#4575b4", "Modere": "#fee090", "Chaud": "#d73027"}  # couleurs du notebook 03

# Variables de l'énoncé (Step 1, Feature Engineering, Supervised learning)
ENONCE_VARS = ["d2m", "slhf", "ssr", "str", "sshf", "ro", "e", "u10", "v10", "sp", "tp"]
# Colonnes qui ne doivent JAMAIS servir de feature (identifiants, coordonnées, cible)
FORBIDDEN = ["time", "target_time", "cell", "lat", "lon", "month", "anomaly_corrected",
             "target_class", "target_label", "t2m_next_C"]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "supervised"
OUT_DIR = PROJECT_ROOT / "outputs" / "supervised"


# --------------------------------------------------------------------------- #
# 1. Chargement et vérification du dataset
# --------------------------------------------------------------------------- #
def load_data():
    """Charge le Train, le Test et les paramètres exportés par le notebook 03."""
    with open(DATA_DIR / "preprocessing_params.json", encoding="utf-8") as fh:
        params = json.load(fh)
    read = lambda name: pd.read_csv(DATA_DIR / name, parse_dates=["time", "target_time"])
    return read("supervised_train.csv"), read("supervised_test.csv"), params


def verify_dataset(train, test, params):
    """Contrôle le dataset par rapport à l'énoncé. Arrête le script si un point bloquant échoue."""
    features = params["feature_columns"]
    dropped = params.get("dropped_features", {})
    lines = ["# Vérification du dataset supervisé", ""]

    def check(ok, text):
        lines.append(f"- [{'OK' if ok else 'ECHEC'}] {text}")
        assert ok, text

    # --- Variables de l'énoncé ---
    present = [v for v in ENONCE_VARS if v in features]
    missing = [v for v in ENONCE_VARS if v not in features]
    extra = [f for f in features if f not in ENONCE_VARS + ["month_sin", "month_cos", "year"]]
    lines += ["## Variables", "",
              f"- Variables de l'énoncé présentes ({len(present)}/11) : {present}",
              f"- Variables de l'énoncé absentes : {missing}"]
    for v in missing:
        lines.append(f"  - `{v}` : {dropped.get(v, 'AUCUNE JUSTIFICATION ENREGISTRÉE')}")
    lines += [f"- Features hors énoncé : {extra} (feature dérivée de u10 et v10, cours 05)",
              "- Mois : encodé par `month_sin` et `month_cos` (encodage cyclique) ; Année : `year`",
              f"- Features utilisées par les modèles ({len(features)}) : {features}", ""]
    check(all(v in dropped for v in missing), "toute variable de l'énoncé absente a une justification dans le notebook 03")

    # --- Fuites de données ---
    lines += ["## Contrôles", ""]
    check(not set(features) & set(FORBIDDEN), "aucune colonne d'identifiant, de coordonnée ou de cible parmi les features")
    check("t2m" not in features, "la température du mois courant (t2m) n'est pas une feature, conformément à l'énoncé")
    for name, part in (("Train", train), ("Test", test)):
        check(all(c in part.columns for c in features + ["target_class"]), f"{name} : toutes les colonnes attendues sont présentes")
        check(not part[features + ["target_class"]].isna().any().any(), f"{name} : aucune valeur manquante")
        check(not part.duplicated(["cell", "time"]).any(), f"{name} : aucun doublon (cellule, mois)")
        check(((part["target_time"].dt.year - part["time"].dt.year) * 12
               + part["target_time"].dt.month - part["time"].dt.month).eq(1).all(), f"{name} : la cible est bien celle du mois suivant")
        check(set(part["target_class"].unique()) == {0, 1, 2}, f"{name} : trois classes (énoncé : trois intervalles de même largeur)")
    edges = params["target"]["edges_C"]
    widths = np.diff(edges)
    check(np.allclose(widths, widths[0]), f"intervalles de même largeur ({widths[0]:.2f} °C), bornes calculées sur le Train")
    relabel = pd.cut(train["t2m_next_C"], bins=[-np.inf, edges[1], edges[2], np.inf], labels=[0, 1, 2]).astype(int)
    check((relabel == train["target_class"]).mean() > 0.9999, "les classes du Train correspondent aux bornes enregistrées")
    check(train["target_time"].max() < test["target_time"].min(), "split chronologique : tout le Train précède le Test")
    check(set(train["cell"]) == set(test["cell"]), "mêmes cellules de la grille dans le Train et le Test")
    check(np.allclose(train[features].mean(), 0, atol=1e-3) and np.allclose(train[features].std(ddof=0), 1, atol=1e-3),
          "features standardisées avec les paramètres du Train")

    # --- Déséquilibre ---
    dist = pd.DataFrame({name: part["target_class"].value_counts().sort_index() for name, part in (("Train", train), ("Test", test))})
    dist.index = CLASS_LABELS
    lines += ["", "## Répartition des classes", "", "| classe | Train (n) | Train (%) | Test (n) | Test (%) |", "|---|---|---|---|---|"]
    for lab in CLASS_LABELS:
        lines.append(f"| {lab} | {dist.loc[lab, 'Train']} | {100 * dist.loc[lab, 'Train'] / len(train):.2f} "
                     f"| {dist.loc[lab, 'Test']} | {100 * dist.loc[lab, 'Test'] / len(test):.2f} |")
    lines += ["", f"Période : Train {train.target_time.min():%Y-%m} → {train.target_time.max():%Y-%m} ({len(train):,} lignes) ; "
                  f"Test {test.target_time.min():%Y-%m} → {test.target_time.max():%Y-%m} ({len(test):,} lignes)."]
    (OUT_DIR / "verification_dataset.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return features


# --------------------------------------------------------------------------- #
# 2. Méthodes de rééquilibrage
# --------------------------------------------------------------------------- #
class SmoteThenUndersample:
    """Combinaison : SMOTE remonte les classes rares jusqu'à l'effectif médian,
    puis le Random Undersampling ramène les classes fréquentes à ce même effectif.

    Les classes sont équilibrées avec moins de points synthétiques qu'un SMOTE complet
    (moins de risque de surapprentissage) et moins de données supprimées qu'un
    undersampling complet (moins de perte d'information).
    """

    def __init__(self, random_state=SEED):
        self.random_state = random_state

    def fit_resample(self, X, y):
        counts = pd.Series(y).value_counts()
        target = int(counts.median())
        up = {c: target for c, n in counts.items() if n < target}
        down = {c: target for c, n in counts.items() if n > target}
        if up:
            X, y = SMOTE(sampling_strategy=up, k_neighbors=5, random_state=self.random_state).fit_resample(X, y)
        if down:
            X, y = RandomUnderSampler(sampling_strategy=down, random_state=self.random_state).fit_resample(X, y)
        return X, y


def get_samplers():
    """Méthodes demandées, dans l'ordre : référence, undersampling, oversampling, combinaisons."""
    return {
        "Aucun (reference)": None,
        "Random Undersampling": RandomUnderSampler(random_state=SEED),
        "Tomek Links": TomekLinks(),
        "Random Oversampling": RandomOverSampler(random_state=SEED),
        "SMOTE": SMOTE(k_neighbors=5, random_state=SEED),
        "ADASYN": ADASYN(n_neighbors=5, random_state=SEED),
        "SMOTE + Tomek Links": SMOTETomek(smote=SMOTE(k_neighbors=5, random_state=SEED), random_state=SEED),
        "SMOTE + Random Undersampling": SmoteThenUndersample(random_state=SEED),
    }


def get_models():
    """Hyperparamètres fixes pour toutes les expériences : seul le rééquilibrage varie.

    - kNN : k impair, features déjà standardisées (cours 06). Vote uniforme : avec un vote
      pondéré par la distance, chaque point d'apprentissage se prédit lui-même et le score
      d'apprentissage vaudrait toujours 1, ce qui masquerait le surapprentissage.
    - SVM : noyau RBF, C = 1, gamma = 'scale' (valeurs par défaut de scikit-learn).
    - RF : valeurs recommandées par le cours 06 pour limiter le surapprentissage
      (max_features = sqrt, min_samples_split et min_samples_leaf > 1, max_samples = 0.7).
    """
    return {
        "kNN": lambda: KNeighborsClassifier(n_neighbors=15, weights="uniform", n_jobs=-1),
        "SVM": lambda: SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED),
        "Random Forest": lambda: RandomForestClassifier(n_estimators=100, max_features="sqrt", min_samples_split=10,
                                                        min_samples_leaf=5, max_samples=0.7, n_jobs=-1, random_state=SEED),
    }


# --------------------------------------------------------------------------- #
# 3. Métriques (cours 07)
# --------------------------------------------------------------------------- #
def evaluate(y_true, y_pred):
    """Matrice de confusion, puis métriques par classe (une classe contre les autres) et moyennes macro."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(axis=0) - tp, cm.sum(axis=1) - tp
    tn = cm.sum() - tp - fp - fn
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.nan_to_num(tp / (tp + fp))
        recall = np.nan_to_num(tp / (tp + fn))
        specificity = np.nan_to_num(tn / (tn + fp))
        f1 = np.nan_to_num(2 * precision * recall / (precision + recall))
    out = {"accuracy": tp.sum() / cm.sum(), "precision_macro": precision.mean(), "recall_macro": recall.mean(),
           "specificity_macro": specificity.mean(), "f1_macro": f1.mean(), "mcc": matthews_corrcoef(y_true, y_pred)}
    for i, lab in enumerate(CLASS_LABELS):
        out.update({f"precision_{lab}": precision[i], f"recall_{lab}": recall[i],
                    f"specificity_{lab}": specificity[i], f"f1_{lab}": f1[i]})
    return out, cm


# --------------------------------------------------------------------------- #
# 4. Expériences
# --------------------------------------------------------------------------- #
def run_experiments(train, test, features, n_sample):
    # Découpage chronologique du Train : Apprentissage puis Validation (jamais aléatoire, cf. énoncé)
    fit_all = train[train["target_time"] < VAL_START]
    val = train[train["target_time"] >= VAL_START]
    assert fit_all["target_time"].max() < val["target_time"].min() < test["target_time"].min()

    # Échantillon stratifié : mêmes proportions de classes que l'Apprentissage complet
    fit, _ = train_test_split(fit_all, train_size=n_sample, stratify=fit_all["target_class"], random_state=SEED)
    X_fit, y_fit = fit[features].to_numpy(), fit["target_class"].to_numpy()
    eval_sets = {"apprentissage": (X_fit, y_fit),
                 "validation": (val[features].to_numpy(), val["target_class"].to_numpy()),
                 "test": (test[features].to_numpy(), test["target_class"].to_numpy())}
    print(f"\nApprentissage : {len(fit_all):,} lignes ({fit_all.target_time.min():%Y-%m} → {fit_all.target_time.max():%Y-%m}), "
          f"échantillon stratifié de {len(fit):,}")
    print(f"Validation    : {len(val):,} lignes ({val.target_time.min():%Y-%m} → {val.target_time.max():%Y-%m})")
    print(f"Test          : {len(test):,} lignes ({test.target_time.min():%Y-%m} → {test.target_time.max():%Y-%m})\n")

    rows, counts, matrices = [], [], {}
    for s_name, sampler in get_samplers().items():
        t0 = time.time()
        # Le rééquilibrage ne reçoit que l'Apprentissage : la Validation et le Test gardent leur distribution réelle
        X_res, y_res = (X_fit, y_fit) if sampler is None else sampler.fit_resample(X_fit, y_fit)
        t_res = time.time() - t0
        n_by_class = np.bincount(y_res, minlength=3)
        counts.append({"methode": s_name, **dict(zip(CLASS_LABELS, n_by_class)), "total": len(y_res),
                       "ratio_max_min": n_by_class.max() / n_by_class.min(), "temps_reechantillonnage_s": round(t_res, 1)})
        print(f"[{s_name}] effectifs = {dict(zip(CLASS_LABELS, n_by_class.tolist()))} ({t_res:.1f} s)")

        for m_name, make_model in get_models().items():
            t0 = time.time()
            model = make_model().fit(X_res, y_res)
            t_fit = time.time() - t0
            for set_name, (X, y) in eval_sets.items():
                metrics, cm = evaluate(y, model.predict(X))
                rows.append({"methode": s_name, "modele": m_name, "ensemble": set_name, **metrics,
                             "n_apprentissage": len(y_res), "temps_entrainement_s": round(t_fit, 1)})
                matrices[(s_name, m_name, set_name)] = cm
            r = rows[-2]  # validation
            print(f"    {m_name:14s} validation : F1 macro = {r['f1_macro']:.4f} | rappel Froid = {r['recall_Froid']:.4f} "
                  f"| précision Froid = {r['precision_Froid']:.4f} | MCC = {r['mcc']:.4f}  ({t_fit:.1f} s)")
    return pd.DataFrame(rows), pd.DataFrame(counts), matrices


# --------------------------------------------------------------------------- #
# 5. Tableaux et figures
# --------------------------------------------------------------------------- #
def overfitting_table(results):
    """Écart entre l'Apprentissage et la Validation : un écart qui grandit signale du surapprentissage."""
    piv = results.pivot_table(index=["methode", "modele"], columns="ensemble", values="f1_macro", sort=False)
    piv["ecart_apprentissage_validation"] = piv["apprentissage"] - piv["validation"]
    return piv.reset_index()


def best_per_model(results):
    """Meilleure méthode par modèle, choisie sur la Validation (F1 macro), puis lue sur le Test."""
    val = results[results["ensemble"] == "validation"]
    test = results[results["ensemble"] == "test"].set_index(["methode", "modele"])
    rows = []
    for m_name, grp in val.groupby("modele", sort=False):
        ref = grp[grp["methode"] == "Aucun (reference)"].iloc[0]
        best = grp.loc[grp["f1_macro"].idxmax()]
        for role, r in (("reference", ref), ("meilleure (validation)", best)):
            t = test.loc[(r["methode"], m_name)]
            rows.append({"modele": m_name, "choix": role, "methode": r["methode"],
                         "val_f1_macro": r["f1_macro"], "val_rappel_Froid": r["recall_Froid"],
                         "test_accuracy": t["accuracy"], "test_f1_macro": t["f1_macro"], "test_mcc": t["mcc"],
                         "test_precision_Froid": t["precision_Froid"], "test_rappel_Froid": t["recall_Froid"],
                         "test_f1_Froid": t["f1_Froid"]})
    return pd.DataFrame(rows)


def fig_class_counts(counts):
    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    counts.set_index("methode")[CLASS_LABELS].plot.bar(ax=ax, color=[COLORS[l] for l in CLASS_LABELS], edgecolor="grey", width=.8)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%d", fontsize=7, rotation=90, padding=2)
    ax.set_title("Effectifs des classes dans l'échantillon d'apprentissage après chaque méthode de rééquilibrage")
    ax.set_xlabel(""); ax.set_ylabel("lignes"); ax.set_ylim(0, counts[CLASS_LABELS].to_numpy().max() * 1.3)
    ax.legend(loc="upper left", ncol=3)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.savefig(OUT_DIR / "fig1_effectifs_apres_reequilibrage.png", dpi=150); plt.close(fig)


def fig_heatmaps(results, set_name, filename):
    metrics = [("accuracy", "Accuracy"), ("f1_macro", "F1 macro"), ("mcc", "MCC"),
               ("precision_Froid", "Précision Froid"), ("recall_Froid", "Rappel Froid"), ("f1_Froid", "F1 Froid")]
    sub = results[results["ensemble"] == set_name]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    for ax, (col, title) in zip(axes.flat, metrics):
        piv = sub.pivot_table(index="methode", columns="modele", values=col, sort=False)
        sns.heatmap(piv, annot=True, fmt=".3f", cmap="viridis", cbar=False, linewidths=.5, ax=ax, annot_kws={"size": 10})
        ax.set_title(title); ax.set_xlabel(""); ax.set_ylabel("")
    fig.suptitle(f"Méthode de rééquilibrage × modèle — ensemble de {set_name}", fontsize=14)
    fig.savefig(OUT_DIR / filename, dpi=150); plt.close(fig)


def fig_minority(results):
    sub = results[results["ensemble"] == "test"]
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5), constrained_layout=True, sharey=True)
    for ax, m_name in zip(axes, sub["modele"].unique()):
        d = sub[sub["modele"] == m_name].set_index("methode")[["precision_Froid", "recall_Froid", "f1_Froid"]]
        d.columns = ["Précision", "Rappel", "F1"]
        d.plot.bar(ax=ax, color=["#9ecae1", "#4575b4", "#253494"], edgecolor="grey", width=.8, legend=ax is axes[0])
        ax.set_title(m_name); ax.set_xlabel(""); ax.set_ylim(0.5, 1.0)
        if ax is axes[0]: ax.legend(loc="upper left", ncol=3)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    axes[0].set_ylabel("score sur le Test")
    fig.suptitle("Classe minoritaire « Froid » : précision, rappel et F1 sur le Test selon la méthode", fontsize=14)
    fig.savefig(OUT_DIR / "fig4_classe_froid_test.png", dpi=150); plt.close(fig)


def fig_overfitting(results):
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5), constrained_layout=True, sharey=True)
    palette = {"apprentissage": "#bdbdbd", "validation": "#fdae61", "test": "#2c7bb6"}
    for ax, m_name in zip(axes, results["modele"].unique()):
        d = results[results["modele"] == m_name].pivot_table(index="methode", columns="ensemble", values="f1_macro", sort=False)
        d[["apprentissage", "validation", "test"]].plot.bar(ax=ax, color=[palette[c] for c in ("apprentissage", "validation", "test")],
                                                            edgecolor="grey", width=.8, legend=ax is axes[0])
        ax.set_title(m_name); ax.set_xlabel(""); ax.set_ylim(0.7, 1.05)
        if ax is axes[0]: ax.legend(loc="upper left", ncol=3)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    axes[0].set_ylabel("F1 macro")
    fig.suptitle("Contrôle du surapprentissage : F1 macro sur l'Apprentissage, la Validation et le Test", fontsize=14)
    fig.savefig(OUT_DIR / "fig5_surapprentissage.png", dpi=150); plt.close(fig)


def fig_confusion(matrices, samplers, models):
    fig, axes = plt.subplots(len(models), len(samplers), figsize=(3.1 * len(samplers), 3.2 * len(models)), constrained_layout=True)
    for i, m_name in enumerate(models):
        for j, s_name in enumerate(samplers):
            cm = matrices[(s_name, m_name, "test")]
            pct = 100 * cm / cm.sum(axis=1, keepdims=True)  # % par classe réelle : la diagonale est le rappel
            sns.heatmap(pct, annot=True, fmt=".1f", cmap="Blues", vmin=0, vmax=100, cbar=False, ax=axes[i, j],
                        xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS if j == 0 else False, annot_kws={"size": 9})
            if i == 0: axes[i, j].set_title(s_name, fontsize=9)
            if j == 0: axes[i, j].set_ylabel(f"{m_name}\nclasse réelle")
            if i == len(models) - 1: axes[i, j].set_xlabel("classe prédite")
    fig.suptitle("Matrices de confusion sur le Test (% par classe réelle)", fontsize=14)
    fig.savefig(OUT_DIR / "fig6_matrices_confusion_test.png", dpi=150); plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-sample", type=int, default=N_SAMPLE, help="taille de l'échantillon stratifié d'apprentissage")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train, test, params = load_data()
    features = verify_dataset(train, test, params)
    results, counts, matrices = run_experiments(train, test, features, args.n_sample)

    results.round(4).to_csv(OUT_DIR / "resultats_complets.csv", index=False)
    counts.round(3).to_csv(OUT_DIR / "effectifs_apres_reequilibrage.csv", index=False)
    gap = overfitting_table(results); gap.round(4).to_csv(OUT_DIR / "ecart_surapprentissage.csv", index=False)
    best = best_per_model(results); best.round(4).to_csv(OUT_DIR / "meilleure_methode_par_modele.csv", index=False)
    cm_rows = [{"methode": s, "modele": m, "ensemble": e, "classe_reelle": CLASS_LABELS[i], **dict(zip([f"predit_{l}" for l in CLASS_LABELS], cm[i]))}
               for (s, m, e), cm in matrices.items() for i in range(3)]
    pd.DataFrame(cm_rows).to_csv(OUT_DIR / "matrices_confusion.csv", index=False)

    fig_class_counts(counts)
    fig_heatmaps(results, "validation", "fig2_comparaison_validation.png")
    fig_heatmaps(results, "test", "fig3_comparaison_test.png")
    fig_minority(results)
    fig_overfitting(results)
    fig_confusion(matrices, list(get_samplers()), list(get_models()))

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("\nÉcart F1 macro Apprentissage − Validation :\n", gap.round(4).to_string(index=False))
    print("\nMeilleure méthode par modèle (choisie sur la Validation) :\n", best.round(4).to_string(index=False))
    print(f"\nRésultats et figures écrits dans {OUT_DIR}")


if __name__ == "__main__":
    main()
