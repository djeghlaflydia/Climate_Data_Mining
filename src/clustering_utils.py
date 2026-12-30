"""Fonctions communes aux notebooks 06 (réglage et comparaison) et 07 (évolution 2015-2025).

Les données d'entrée sont celles écrites par le notebook 05 (data/unsupervised/) : rien n'y est recalculé.
Les textes des figures sont en anglais car elles sont reprises dans le rapport.
"""
import json
import time

import numpy as np
import pandas as pd
import torch
from matplotlib.colors import to_rgba
from scipy.cluster.hierarchy import fcluster
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.special import logsumexp
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.preprocessing import StandardScaler

SEED = 42
torch.set_num_threads(2)

# Palette fixe : une couleur par zone climatique, identique dans toutes les figures (Z1 = la plus froide)
ZONE_COLORS = ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#CC79A7", "#D55E00"]


# ------------------------------------------------------------------ Données
def load_unsupervised(root):
    """Dataset et liste des features produits par le notebook 05."""
    data = pd.read_csv(root / "data" / "unsupervised" / "unsupervised_dataset.csv")
    with open(root / "data" / "unsupervised" / "unsupervised_params.json", encoding="utf-8") as fh:
        params = json.load(fh)
    return data, params


def prepare_year(data, features, year, pca_variance=0.95):
    """Standardisation et ACP d'une année : mêmes réglages que le notebook 05."""
    d = data[data["year"] == year].reset_index(drop=True)
    X = StandardScaler().fit_transform(d[features].values)
    pca = PCA(n_components=pca_variance, random_state=SEED).fit(X)
    return d, X, pca.transform(X), pca


# ------------------------------------------------------------------ Algorithmes
def fit_kmeans(X, k, seed=SEED, n_init=10):
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(X)


def cut_tree(Z, k):
    return fcluster(Z, t=k, criterion="maxclust") - 1


def fit_dbscan(X, eps, min_samples):
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)       # -1 = bruit


class AutoEncoder(torch.nn.Module):
    """Auto-encodeur dense symétrique : entrée -> hidden[0] -> hidden[1] -> latent -> ... -> entrée."""

    def __init__(self, n_in, hidden, latent):
        super().__init__()
        h1, h2 = hidden
        act = torch.nn.ELU
        self.encoder = torch.nn.Sequential(torch.nn.Linear(n_in, h1), act(), torch.nn.Linear(h1, h2), act(),
                                           torch.nn.Linear(h2, latent))
        self.decoder = torch.nn.Sequential(torch.nn.Linear(latent, h2), act(), torch.nn.Linear(h2, h1), act(),
                                           torch.nn.Linear(h1, n_in))

    def forward(self, x):
        return self.decoder(self.encoder(x))


def train_autoencoder(X, hidden=(32, 16), latent=4, epochs=150, batch=256, lr=2e-3, seed=SEED, X_val=None):
    """Entraîne l'auto-encodeur (MSE, Adam, pas décroissant) ; renvoie le modèle et l'historique des erreurs."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Xt = torch.tensor(X, dtype=torch.float32)
    Xv = None if X_val is None else torch.tensor(X_val, dtype=torch.float32)
    model = AutoEncoder(X.shape[1], hidden, latent)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    hist = []
    for _ in range(epochs):
        model.train()
        order = torch.tensor(rng.permutation(len(Xt)))
        for i in range(0, len(Xt), batch):
            xb = Xt[order[i:i + batch]]
            loss = torch.nn.functional.mse_loss(model(xb), xb)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            hist.append((float(torch.nn.functional.mse_loss(model(Xt), Xt)),
                         np.nan if Xv is None else float(torch.nn.functional.mse_loss(model(Xv), Xv))))
    return model, np.array(hist)


def encode(model, X):
    with torch.no_grad():
        return model.encoder(torch.tensor(X, dtype=torch.float32)).numpy().astype(float)


def explained(model, X):
    """Part de variance reconstruite (1 - SSE/SST), comparable à la variance expliquée de l'ACP."""
    with torch.no_grad():
        R = model(torch.tensor(X, dtype=torch.float32)).numpy()
    return 1 - ((X - R) ** 2).sum() / ((X - X.mean(0)) ** 2).sum()


# ------------------------------------------------------------------ Métriques
def inertia_parts(X, labels):
    mu, wss, bss = X.mean(axis=0), 0.0, 0.0
    for k in np.unique(labels):
        g = X[labels == k]; c = g.mean(axis=0)
        wss += ((g - c) ** 2).sum(); bss += len(g) * ((c - mu) ** 2).sum()
    return wss, bss


def dunn_index(X, labels):
    groups = [X[labels == k] for k in np.unique(labels)]
    diam = max(pdist(g).max() if len(g) > 1 else 0.0 for g in groups)
    inter = min(cdist(groups[i], groups[j]).min() for i in range(len(groups)) for j in range(i + 1, len(groups)))
    return inter / diam


def dbcv(X, labels):
    """Density-Based Clustering Validation (Moulavi et al., 2014), entre -1 et 1.

    Compare la densité la plus faible à l'intérieur des clusters à la densité la plus forte entre clusters.
    Aucune hypothèse de forme ; le bruit (-1) est pénalisé car chaque cluster est pondéré par sa part du total.
    """
    ks = [k for k in np.unique(labels) if k >= 0 and (labels == k).sum() > 2]
    if len(ks) < 2:
        return np.nan
    dim, core, internal, pts, sparse = X.shape[1], {}, {}, {}, {}
    for k in ks:
        P = X[labels == k]; D = squareform(pdist(P)); n = len(P)
        with np.errstate(divide="ignore"):
            L = -dim * np.log(D)
        np.fill_diagonal(L, -np.inf)
        L[np.isposinf(L)] = 700.0                                       # points confondus
        cd = np.exp(-(logsumexp(L, axis=1) - np.log(n - 1)) / dim)      # distance-coeur de tous les points
        M = np.maximum(np.maximum(cd[:, None], cd[None, :]), D); np.fill_diagonal(M, 0)
        T = minimum_spanning_tree(M).tocoo()
        deg = np.bincount(np.r_[T.row, T.col], minlength=n)
        inn = deg > 1
        inner = inn[T.row] & inn[T.col]
        sparse[k] = T.data[inner].max() if inner.any() else T.data.max()
        pts[k], core[k] = (P[inn], cd[inn]) if inn.any() else (P, cd)
    sep = {k: np.inf for k in ks}
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            s = np.maximum(np.maximum(core[a][:, None], core[b][None, :]), cdist(pts[a], pts[b])).min()
            sep[a], sep[b] = min(sep[a], s), min(sep[b], s)
    return float(sum((labels == k).sum() / len(X) * (sep[k] - sparse[k]) / max(sep[k], sparse[k]) for k in ks))


def spatial_coherence(d, labels):
    """Part des paires de cellules voisines (N-S, E-O) de même cluster. lat/lon ne sont jamais des features :
    c'est donc un contrôle externe. Les cellules de bruit comptent comme différentes de tout le monde."""
    i = np.round((d["lat"] - d["lat"].min()) / 0.2).astype(int).values
    j = np.round((d["lon"] - d["lon"].min()) / 0.2).astype(int).values
    G = np.full((i.max() + 2, j.max() + 2), -9); G[i, j] = labels
    same = tot = 0
    for A, B in ((G[1:], G[:-1]), (G[:, 1:], G[:, :-1])):
        ok = (A != -9) & (B != -9)
        tot += ok.sum(); same += (ok & (A == B) & (A >= 0)).sum()
    return same / tot


def eta2(values, labels):
    """Part de variance d'une variable expliquée par la partition (bruit = un groupe à part)."""
    s = pd.Series(np.asarray(values)); g = s.groupby(np.asarray(labels))
    return float((g.size() * (g.mean() - s.mean()) ** 2).sum() / ((s - s.mean()) ** 2).sum())


def evaluate(X, labels):
    """Indices internes, calculés hors bruit (nécessaire pour DBSCAN ; `noise_pct` les remet en contexte)."""
    m = labels >= 0; k = len(np.unique(labels[m]))
    sizes = np.bincount(labels[m]) if m.any() else np.array([0])
    out = {"k": k, "noise_pct": 100 * (~m).mean(), "largest_pct": 100 * sizes.max() / len(labels), "smallest": int(sizes[sizes > 0].min())}
    if k < 2:
        return {**out, **{c: np.nan for c in ["wcss", "bss_tss", "silhouette", "db", "ch", "dunn", "dbcv"]}}
    w, b = inertia_parts(X[m], labels[m])
    return {**out, "wcss": w, "bss_tss": 100 * b / (w + b), "silhouette": silhouette_score(X[m], labels[m]),
            "db": davies_bouldin_score(X[m], labels[m]), "ch": calinski_harabasz_score(X[m], labels[m]),
            "dunn": dunn_index(X[m], labels[m]), "dbcv": dbcv(X, labels)}


# ------------------------------------------------------------------ Alignement et tendances
def relabel_by_temperature(labels, t):
    """0 = cluster le plus froid ; le bruit reste à -1."""
    labels = np.asarray(labels); m = labels >= 0
    order = pd.Series(np.asarray(t)[m]).groupby(labels[m]).mean().sort_values().index
    lut = {o: n for n, o in enumerate(order)}; lut[-1] = -1
    return np.array([lut[v] for v in labels])


def match_to_reference(centers, ref):
    """Appariement hongrois : renvoie pour chaque centre l'indice du centre de référence associé."""
    r, c = linear_sum_assignment(cdist(centers, ref, "sqeuclidean"))
    return c[np.argsort(r)]


def mann_kendall(y):
    """Test de tendance de Mann-Kendall (bilatéral, p-value par 20 000 permutations) et pente de Theil-Sen."""
    y = np.asarray(y, float); n = len(y); i, j = np.triu_indices(n, 1)
    S = np.sign(y[j] - y[i]).sum(); slope = np.median((y[j] - y[i]) / (j - i))
    rng = np.random.default_rng(SEED)
    P = np.array([np.sign(p[j] - p[i]).sum() for p in (rng.permutation(y) for _ in range(20000))])
    return slope, (np.sum(np.abs(P) >= abs(S)) + 1) / (len(P) + 1)


def draw_cells(ax, d, colors=None, values=None, **kw):
    """Carte sans trous : une case de 0,2° par cellule (colors = une couleur par cellule, ou values + cmap)."""
    i = np.round((d["lat"] - d["lat"].min()) / 0.2).astype(int).values
    j = np.round((d["lon"] - d["lon"].min()) / 0.2).astype(int).values
    ext = [d["lon"].min() - .1, d["lon"].min() + .2 * j.max() + .1, d["lat"].min() - .1, d["lat"].min() + .2 * i.max() + .1]
    if colors is not None:
        G = np.ones((i.max() + 1, j.max() + 1, 4)); G[..., 3] = 0
        G[i, j] = [to_rgba(c) for c in colors]
    else:
        G = np.full((i.max() + 1, j.max() + 1), np.nan); G[i, j] = values
    return ax.imshow(G, origin="lower", extent=ext, interpolation="nearest", **kw)


class timer:
    def __enter__(self): self.t = time.perf_counter(); return self
    def __exit__(self, *a): self.s = time.perf_counter() - self.t
