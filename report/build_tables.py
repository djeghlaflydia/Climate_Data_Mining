"""Copie les figures et écrit les tableaux LaTeX du rapport à partir des CSV produits par les notebooks (aucune valeur saisie à la main).

Usage : python report/build_tables.py   puis   cd report && latexmk -pdf report.tex
"""
import io, json, re, shutil
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
C, E, S, T = ROOT / "outputs/clustering_comparison", ROOT / "outputs/clustering_evolution", ROOT / "outputs/report_figures", ROOT / "report/tables"
f = lambda v, n=2: "--" if pd.isna(v) else f"{v:.{n}f}".replace("-", "$-$")
def write(name, spec, head, rows):
    body = "\n".join(r if r.startswith("\\") else r + r" \\" for r in rows)
    (T / f"{name}.tex").write_text(f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n", encoding="utf-8")
A = ["K-Means", "AGNES (Ward)", "DBSCAN", "AE-KMeans"]; SP = {"no PCA": "no", "PCA": "yes"}
ZN = ["Z1 Tell and coast", "Z2 High Plateaus", "Z3 Northern Sahara", "Z4 Hoggar--Tassili", "Z5 Central Sahara", "Z6 Tanezrouft, far south"]

# ---- supervisé : résultats du notebook 04 (relus par le notebook 08)
m = pd.read_csv(S / "supervised_metrics_from_nb04.csv"); pm = lambda s: str(s).replace(" ± ", " $\\pm$ ")
EN = {"kNN (défaut)": "kNN, default", "SVM (défaut)": "SVM, default", "Random Forest (défaut)": "Random Forest, default", "AdaBoost (défaut)": "AdaBoost, default", "kNN (réglé)": "kNN", "SVM (réglé)": "SVM",
      "Random Forest (BO)": "Random Forest", "AdaBoost (BO)": "AdaBoost", "Vote hard": "Hard voting", "Vote soft": "Soft voting"}
te, va = m[m["set"] == "test"].set_index("model"), m[m["set"] == "validation"].set_index("model")
rows = []
for i, k in enumerate(EN):
    if i == 4: rows.append(r"\midrule")
    r = te.loc[k]; rows.append(" & ".join([EN[k], pm(va.loc[k, "f1_macro"]), pm(r["f1_macro"]), pm(r["accuracy"]), pm(r["mcc"]), pm(r["recall_Froid"]), pm(r["precision_Froid"])]))
write("supervised", "lcccccc", r"Model & F1 val. & F1 test & Accuracy & MCC & Recall Cold & Precision Cold", rows)
rows = []
for k in list(EN)[4:]:
    r = te.loc[k]; rows.append(" & ".join([EN[k]] + [pm(r[f"{a}_{c}"]) for c in ("Froid", "Modere", "Chaud") for a in ("precision", "recall", "f1")]))
write("supervised_per_class", "lccccccccc", r"& \multicolumn{3}{c}{Cold} & \multicolumn{3}{c}{Moderate} & \multicolumn{3}{c}{Hot} \\ Model & P & R & F1 & P & R & F1 & P & R & F1", rows)
nb = json.load(open(ROOT / "notebooks/04_supervised_learning.ipynb", encoding="utf-8"))
tab = lambda i: [pd.read_html(io.StringIO("".join(o["data"]["text/html"])))[0] for o in nb["cells"][i]["outputs"] if "text/html" in o.get("data", {})]
r = tab(22)[0]; r.columns = range(r.shape[1]); r = r.iloc[:, [0, 1, 2, 3, 4, 5, 7]]
en = {"Random Undersampling": "Random undersampling (RUS)", "Random Oversampling": "Random oversampling", "SMOTE + Random Undersampling": "SMOTE + RUS", "Aucun (reference)": "None (reference)"}
write("resampling", "lrccccc", r"Method & Rate & kNN & SVM & Random Forest & Mean F1 & Mean recall Cold",
      [" & ".join([en.get(x[0], x[0]), f"{100 * x[1]:.0f}\\,\\%", pm(x[2]), pm(x[3]), pm(x[4]), f(x[5], 4), f(x[7], 3)]) for x in r.itertuples(index=False, name=None) for x in [dict(zip([0, 1, 2, 3, 4, 5, 7], x))]])
k_, s_ = tab(28)[0], tab(28)[1]
def grid(t):
    c = [a[0] if not str(a[0]).startswith("Unnamed") else a[1] for a in t.columns] if t.columns.nlevels > 1 else list(t.columns); t = t.copy(); t.columns = ["config"] + c[1:]
    return t[["config", "f1_macro"]][t["config"].astype(str).str.contains("=")]
k_, s_ = grid(k_), grid(s_)
d = k_["config"].str.extract(r"metric=(\w+), n_neighbors=(\d+), weights=(\w+)"); k_ = k_.assign(me=d[0], n=d[1].astype(int), w=d[2]).pivot(index="n", columns=["me", "w"], values="f1_macro")
write("grid_knn", "rcccc", r"$k$ & Eucl., uniform & Eucl., distance & Manh., uniform & Manh., distance", [" & ".join([str(n)] + [pm(k_.loc[n, c]) for c in (("euclidean", "uniform"), ("euclidean", "distance"), ("manhattan", "uniform"), ("manhattan", "distance"))]) for n in k_.index])
d = s_["config"].str.extract(r"C=([\d.]+), gamma=([\d.]+)").astype(float); s_ = s_.assign(C=d[0], g=d[1]).pivot(index="C", columns="g", values="f1_macro")
write("grid_svm", "rcccc", "$C$ & " + " & ".join(f"$\\gamma={g:g}$" for g in s_.columns), [" & ".join([f"{c:g}"] + [pm(v) for v in s_.loc[c]]) for c in s_.index])

# ---- comparaison des algorithmes
def line(r, best=()): return r
s = pd.read_csv(C / "summary_two_years.csv").set_index(["algorithm", "space"])
rows = []
for a in A:
    for sp in SP:
        r = s.loc[(a, sp)]
        rows.append(" & ".join([a if sp == "no PCA" else "", SP[sp], f"{r['k']:.0f}", f(r["noise_pct"], 1), f(r["largest_pct"], 0), f(r["silhouette_full"]), f(r["db_full"]), f(r["ch_full"], 0), f(r["bss_tss_full"], 1), f(r["dbcv_full"]), f(r["spatial_coherence"]), f(r["external_eta2"]), f(r["stability"]), f(r["seconds"], 2)]))
write("comparison", "lcrrrrrrrrrrrr", r"Algorithm & PCA & $k$ & \rotatebox{70}{Noise (\%)} & \rotatebox{70}{Largest cl. (\%)} & \rotatebox{70}{Silhouette} & \rotatebox{70}{Davies-Bouldin} & \rotatebox{70}{Calinski-Har.} & \rotatebox{70}{BSS/TSS (\%)} & \rotatebox{70}{DBCV} & \rotatebox{70}{Spatial coh.} & \rotatebox{70}{External $\eta^2$} & \rotatebox{70}{Stability} & \rotatebox{70}{Time (s)}", rows)
c = pd.read_csv(C / "algorithm_comparison.csv"); rows = []
for y in (2015, 2025):
    if y == 2025: rows.append(r"\midrule")
    for a in A:
        for sp in SP:
            r = c[(c["year"] == y) & (c["algorithm"] == a) & (c["space"] == sp)].iloc[0]
            rows.append(" & ".join([str(y), a, SP[sp], f"{r['k']:.0f}", f(r["noise_pct"], 1), f(r["sil_native"]), f(r["silhouette_full"]), f(r["db_native"]), f(r["db_full"]), f(r["bss_tss_full"], 1), f(r["dunn_full"], 3), f(r["dbcv_full"]), f(r["external_eta2"]), f(r["stability"]) + " $\\pm$ " + f(r["stability_sd"])]))
write("comparison_by_year", "rlcrrrrrrrrrrr", r"Year & Algorithm & PCA & $k$ & Noise & \multicolumn{2}{c}{Silhouette} & \multicolumn{2}{c}{Davies-Bouldin} & BSS/TSS & Dunn & DBCV & Ext. $\eta^2$ & Stability \\ & & & & (\%) & native & full & native & full & (\%) & & & &", rows)
l = pd.read_csv(C / "agnes_linkage.csv")
write("linkage", "rlrrrrl", r"Year & Linkage & Cophenetic & Silhouette & Largest (\%) & External $\eta^2$ & Cluster sizes", [" & ".join([str(r.year), r.linkage, f(r.cophenetic), f(r.silhouette), f(r.largest_pct, 1), f(r.external_eta2), r.sizes]) for r in l.itertuples()])
d = pd.read_csv(C / "dbscan_grid.csv"); ok = d[(d["k"] >= 2) & (d["noise_pct"] <= 10)]; b = ok.loc[ok.groupby(["year", "space"])["dbcv"].idxmax()]
core = d[d["k"].between(3, 15) & (d["largest_pct"] <= 50)].sort_values("noise_pct")
one = lambda r: " & ".join([str(r.year), SP[r.space], str(r.min_samples), f(r.eps), str(r.k), f(r.noise_pct, 1), f(r.largest_pct, 1), f(r.silhouette), f(r.dbcv), f(r.ari_kmeans_core)])
write("dbscan", "rcrrrrrrrr", r"Year & PCA & min\_samples & $\varepsilon$ & $k$ & Noise (\%) & Largest (\%) & Silhouette & DBCV & ARI with K-Means", [r"\multicolumn{10}{l}{\textit{Retained by the rule (noise $\leq$ 10\,\%, highest DBCV)}}\\"] + [one(r) for r in b.itertuples()] + [r"\midrule", r"\multicolumn{10}{l}{\textit{Dense-core regime (3--15 clusters, none above 50\,\% of the cells)}}\\"] + [one(r) for r in core.itertuples()])
g = pd.read_csv(C / "autoencoder_grid.csv").groupby(["space", "hidden", "latent"])[["ev_val", "ev_pca_val"]].mean().reset_index()
rows = []
for sp in SP:
    for la in sorted(g[g["space"] == sp]["latent"].unique()):
        q = g[(g["space"] == sp) & (g["latent"] == la)].set_index("hidden"); rows.append(" & ".join([SP[sp], str(la), f(100 * q.loc["32-16", "ev_val"], 1), f(100 * q.loc["64-32", "ev_val"], 1), f(100 * q.loc["64-32", "ev_pca_val"], 1)]))
write("autoencoder", "crrrr", r"PCA input & Latent dim. & AE 32--16 (\%) & AE 64--32 (\%) & PCA, same dim. (\%)", rows)
e = pd.read_csv(C / "autoencoder_seed_stability.csv")
write("ae_seeds", "rcrrrr", r"Year & PCA & Mean ARI between seeds & Min. ARI & Silhouette (37 feat.) & Variance rebuilt (\%)", [" & ".join([str(r.year), SP[r.space], f(r.ari_between_seeds), f(r.ari_min), f(r.sil_full_mean, 3) + " $\\pm$ " + f(r.sil_full_sd, 3), f(100 * r.ev, 1)]) for r in e.itertuples()])
ag = {y: pd.read_csv(C / f"agreement_ari_{y}.csv", index_col=0) for y in (2015, 2025)}; n = ag[2015].index
sh = [x.replace(" | no PCA", "").replace(" | PCA", " (PCA)").replace("AGNES (Ward)", "AGNES") for x in n]
write("agreement", "l" + "r" * 8, " & " + " & ".join(f"\\rotatebox{{60}}{{{x}}}" for x in sh), [" & ".join([sh[i]] + ["" if i == j else f((ag[2015] if j > i else ag[2025]).iloc[i, j]) for j in range(8)]) for i in range(8)])

# ---- évolution
p = pd.read_csv(E / "zone_profiles.csv", index_col=0)
write("zones", "lrrrrrrrrrr", r"Zone & Area & Lat. & \multicolumn{4}{c}{t2m (\textdegree C)} & \multicolumn{2}{c}{str (W/m\textsuperscript{2})} & Pressure & Rain \\ & (\%) & (\textdegree N) & mean & Jan & Jul & ampl. & mean & ampl. & (hPa) & (mm/yr)",
      [" & ".join([z, f(r["area_pct"], 1), f(r["lat"], 1), f(r["t2m_mean"], 1), f(r["t2m_01"], 1), f(r["t2m_07"], 1), f(r["t2m_amp"], 1), f(r["str_mean"], 0), f(r["str_amp"], 0), f(r["sp"], 0), f(r["tp"], 0)]) for z, (_, r) in zip(ZN, p.iterrows())])
t = pd.read_csv(E / "trends_reading_A.csv", index_col=[0, 1]); B = pd.read_csv(E / "trends_reading_B.csv", index_col=0)
pv = lambda v: "$<$0.001" if v < .001 else f(v, 3)
rows = [" & ".join([z, *sum([[f(t.loc[(g, str(i)), "slope_per_year"], 2), pv(t.loc[(g, str(i)), "p_value"])] for g in ("t2m on fixed cells", "str on fixed cells", "area (yearly clusters)")], []), f(B.iloc[i]["slope_per_year"], 2), pv(B.iloc[i]["p_value"])]) for i, z in enumerate(ZN)]
write("trends", "lrrrrrrrr", r"& \multicolumn{4}{c}{Climate on fixed cells} & \multicolumn{4}{c}{Area of the zone (pp/yr)} \\ \cmidrule(lr){2-5}\cmidrule(lr){6-9} & \multicolumn{2}{c}{t2m (\textdegree C/yr)} & \multicolumn{2}{c}{str (W/m\textsuperscript{2}/yr)} & \multicolumn{2}{c}{A: yearly clusters} & \multicolumn{2}{c}{B: frozen zones} \\ Zone & slope & $p$ & slope & $p$ & slope & $p$ & slope & $p$", rows)
q = pd.read_csv(E / "yearly_quality.csv"); k2 = pd.read_csv(E / "k2_cold_cluster_size.csv").set_index("year"); sh_ = pd.read_csv(E / "warmward_shift.csv").set_index("year"); a = pd.read_csv(E / "area_frozen_zones.csv").set_index("year"); aa = pd.read_csv(E / "area_yearly_clusters.csv").set_index("year")
write("yearly_quality", "rrrrrrrrr", r"Year & Silhouette & Davies-Bouldin & BSS/TSS (\%) & Spatial coh. & ARI, prev. year & To warmer (\%) & To cooler (\%) & Net (\%)",
      [" & ".join([str(int(r.year)), f(r.silhouette, 3), f(r.db), f(r.bss_tss, 1), f(r.spatial_coherence, 3), f(r.ari_previous_year), f(sh_.loc[r.year, "warmer"], 1), f(sh_.loc[r.year, "cooler"], 1), f(sh_.loc[r.year, "net"], 1)]) for r in q.itertuples()])
write("areas", "r" + "r" * 12, r"& \multicolumn{6}{c}{A: yearly clusters} & \multicolumn{6}{c}{B: frozen zones} \\ \cmidrule(lr){2-7}\cmidrule(lr){8-13} Year & " + " & ".join(["Z%d" % i for i in range(1, 7)] * 2), [" & ".join([str(y)] + [f(v, 1) for v in aa.loc[y]] + [f(v, 1) for v in a.loc[y]]) for y in a.index])
r = pd.read_csv(E / "robustness.csv"); nm = {"reference (24 features, k = 6)": "Reference (24 features, $k=6$)", "t2m only": "t2m only (no str)", "without 2022-2024": "Without 2022--2024"}
write("robustness", "lcccc", r"& \multicolumn{2}{c}{Hottest zone area (pp/yr)} & \multicolumn{2}{c}{Net warmward shift (pp/yr)} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-5} Variant & slope & $p$ & slope & $p$", [" & ".join([nm.get(x.variant, "$" + x.variant.replace(" ", "") + "$"), f(x.hottest_zone_slope), pv(x.hottest_zone_p), f(x.net_shift_slope), pv(x.net_shift_p)]) for x in r.itertuples()])
k = pd.read_csv(E / "temporal_consistency_by_k.csv")
write("k2", "l" + "r" * 11, "Year & " + " & ".join(map(str, k2.index)), ["Yearly scaler & " + " & ".join(f(v, 0) for v in k2.iloc[:, 0]), "Common scaler & " + " & ".join(f(v, 0) for v in k2.iloc[:, 1])])
write("consistency", "l" + "r" * len(k), "$k$ & " + " & ".join(map(str, k["k"])), ["Mean ARI & " + " & ".join(f(v) for v in k["mean_ari_between_years"]), "Minimum ARI & " + " & ".join(f(v) for v in k["min"])])
print("tables :", sorted(x.name for x in T.glob("*.tex")))

FIG = ROOT / "report/figures"; FIG.mkdir(exist_ok=True)
for n in re.findall(r"includegraphics\[[^]]*\]\{([^}]+)\}", (ROOT / "report/report.tex").read_text(encoding="utf-8")):
    shutil.copy(next(d / n for d in (C, E, S) if (d / n).exists()), FIG / n)
print("figures :", len(list(FIG.glob("*.png"))))
