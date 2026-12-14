"""Fonctions et constantes communes aux notebooks du projet ERA5-Land Algérie.

Tout ce qui était recopié d'un notebook à l'autre (conversion des unités, moyenne
régionale, correction de l'artefact 2022-2024, tableau des outliers, frontière)
est écrit une seule fois ici, avec exactement les mêmes calculs.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
from shapely import contains_xy
from shapely.geometry import shape
from shapely.ops import unary_union

# ---------------- Chemins (relatifs à la racine du projet) ----------------
RAW_FILE = Path("data") / "raw" / "era5_algeria_raw.nc"
BOUNDARY_FILE = Path("data") / "raw" / "dz.json"
REDUCED_FILE = Path("data") / "processed" / "era5_algeria_masked_2x2_v2.nc"   # écrit par le notebook 01

# ---------------- Variables ----------------
BASE = ["d2m", "t2m", "slhf", "ssr", "str", "sshf", "ro", "e", "u10", "v10", "sp", "tp"]
ALL = BASE + ["wind10_speed"]
ACCUMULATED = ["slhf", "ssr", "str", "sshf", "ro", "e", "tp"]   # variables accumulées ERA5-Land
LABELS = {"d2m": "Point de rosee 2 m (°C)", "t2m": "Temperature 2 m (°C)", "slhf": "Flux chaleur latente (W/m²)",
          "ssr": "Rayonnement solaire net (W/m²)", "str": "Rayonnement thermique net (W/m²)",
          "sshf": "Flux chaleur sensible (W/m²)", "ro": "Ruissellement (mm/j)", "e": "Evaporation (mm/j)",
          "u10": "Vent u10 (m/s)", "v10": "Vent v10 (m/s)", "sp": "Pression surface (hPa)",
          "tp": "Precipitation (mm/j)", "wind10_speed": "Vitesse du vent 10 m (m/s)"}
UNITS = {"d2m": "°C", "t2m": "°C", "slhf": "W/m²", "ssr": "W/m²", "str": "W/m²", "sshf": "W/m²",
         "ro": "mm/j", "e": "mm/j", "tp": "mm/j", "u10": "m/s", "v10": "m/s", "wind10_speed": "m/s", "sp": "hPa"}

# ---------------- Artefact ERA5-Land documenté par l'ECMWF ----------------
AFFECTED = pd.date_range("2022-09-01", "2024-02-01", freq="MS")   # 18 mois où les variables accumulées sont ÷ 2
REF_YEARS = (2015, 2021)                                           # années saines servant de normale


def check_file(root, rel_path, hint):
    """Arrête avec un message clair si un fichier attendu est absent."""
    if not (root / rel_path).exists():
        raise FileNotFoundError(f"{rel_path} introuvable : {hint}")
    return root / rel_path


# ---------------- Frontière et masque de l'Algérie ----------------
def load_boundary(root):
    """Polygone de l'Algérie (GeoJSON, longitude/latitude WGS84)."""
    with open(root / BOUNDARY_FILE, encoding="utf-8") as f:
        geojson = json.load(f)
    return unary_union([shape(ft["geometry"]) for ft in geojson["features"] if ft.get("geometry") is not None])


def make_algeria_mask(ds, root):
    """Masque booléen : True si le centre de la cellule est strictement à l'intérieur du polygone."""
    geometry = load_boundary(root)
    lon2d, lat2d = np.meshgrid(ds["longitude"].values, ds["latitude"].values)
    mask = xr.DataArray(contains_xy(geometry, lon2d, lat2d), dims=("latitude", "longitude"),
                        coords={"latitude": ds["latitude"], "longitude": ds["longitude"]})
    return mask, geometry


def draw_boundary(ax, geometry, **style):
    """Trace le contour de l'Algérie sur une carte."""
    for g in getattr(geometry, "geoms", [geometry]):
        x, y = g.exterior.xy
        ax.plot(x, y, **style)


# ---------------- Unités, domaine et moyenne régionale ----------------
def convert_units(ds):
    """Unités d'analyse (le fichier d'origine n'est pas modifié).

    K -> °C ; J/m² par jour -> W/m² ; m par jour -> mm/j ; Pa -> hPa ; + vitesse du vent à 10 m.
    Seules les variables présentes dans `ds` sont converties.
    """
    conv = xr.Dataset(coords=ds.coords)
    for v in ds.data_vars:
        if v in ("d2m", "t2m"):
            conv[v] = ds[v] - 273.15
        elif v in ("slhf", "ssr", "str", "sshf"):
            conv[v] = ds[v] / 86400.0
        elif v in ("ro", "e", "tp"):
            conv[v] = ds[v] * 1000.0
        elif v == "sp":
            conv[v] = ds[v] / 100.0
        elif v in ("u10", "v10"):
            conv[v] = ds[v]
    if "u10" in ds and "v10" in ds:
        conv["wind10_speed"] = np.hypot(ds["u10"], ds["v10"])
    return conv


def domain_cells(conv):
    """Cellules du domaine (au moins une valeur de t2m) et leurs indices (lat, lon)."""
    valid_cells = conv["t2m"].notnull().any("valid_time")
    vm = valid_cells.values
    ilat, ilon = np.where(vm)
    return valid_cells, vm, ilat, ilon


def regional_mean(conv, variables):
    """Série mensuelle régionale : moyenne pondérée par cos(latitude), cellules NaN ignorées."""
    w = np.cos(np.deg2rad(conv.latitude))
    out = pd.DataFrame({v: conv[v].weighted(w).mean(("latitude", "longitude")).to_series() for v in variables})
    out.index = pd.to_datetime(out.index)
    return out


def climatology(reg, ref_years=REF_YEARS):
    """Moyenne et écart-type de chaque mois calendaire sur `ref_years`, alignés sur les dates de `reg`."""
    ref = reg[(reg.index.year >= ref_years[0]) & (reg.index.year <= ref_years[1])]
    g = ref.groupby(ref.index.month)
    return g.mean().loc[reg.index.month].values, g.std().loc[reg.index.month].values


def correct_artifact(conv, variables, factor, months=AFFECTED):
    """Multiplie `variables` par `factor` sur les mois de l'artefact ; les autres mois ne changent pas."""
    out = conv.copy()
    sel = conv.valid_time.dt.strftime("%Y-%m").isin(months.strftime("%Y-%m"))
    for v in variables:
        out[v] = xr.where(sel, conv[v] * factor, conv[v])
    return out.transpose("valid_time", "latitude", "longitude")


# ---------------- Outliers (cours 03 : IQR et Z-score) ----------------
def outlier_table(d, cols):
    """Nombre et % d'outliers par la règle IQR (1,5 × IQR) et le Z-score (|z| > 3), avec l'asymétrie."""
    rows = []
    for v in cols:
        x = d[v].dropna().values
        q1, q3 = np.percentile(x, [25, 75])
        i = q3 - q1
        iqr_n = int(((x < q1 - 1.5 * i) | (x > q3 + 1.5 * i)).sum())
        z = (x - x.mean()) / x.std(ddof=1)
        z_n = int((np.abs(z) > 3).sum())
        rows.append({"variable": v, "outliers IQR (n)": iqr_n, "% IQR": 100 * iqr_n / len(x),
                     "outliers Z>3 (n)": z_n, "% Z-score": 100 * z_n / len(x), "skew": stats.skew(x)})
    return pd.DataFrame(rows).set_index("variable")
