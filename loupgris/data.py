"""Données GPS réelles : loups d'Alberta (Latham), chargement, nettoyage et pas.

Source
------
Latham A. D. M., Latham M. C., Boyce M. S., Boutin S. « Latham Alberta
Wolves », Movebank Data Repository, doi:10.5441/001/1.7vr1k987, licence CC0.
Fichier : ``data/Latham Alberta Wolves.csv`` (format d'export Movebank).

Correspondance des colonnes (vérifiée sur le fichier réel)
----------------------------------------------------------
    wolf_id   <- ``individual-local-identifier`` (converti en chaîne, ex. "1")
    timestamp <- ``timestamp`` (« 2006-02-06 19:01:55.000 », UTC) -> tz-aware UTC
    lat       <- ``location-lat``  (degrés, WGS84)
    lon       <- ``location-long`` (degrés, WGS84)
    dop       <- ``gps:dop``
    fix_type  <- ``gps:fix-type`` (2 = fix 2D, 3 = fix 3D)
Les lignes ``visible == false`` (marquées aberrantes dans Movebank) sont
retirées ; il n'y en a aucune dans l'export utilisé.

API partagée (utilisée aussi par le module « controle » pour le HMM réel)
-----------------------------------------------------------------------
- ``load_latham(path) -> DataFrame`` : relevés nettoyés.
- ``make_steps(df, dt_h=2, tol_min=15, max_dop=None) -> DataFrame`` : pas
  réguliers de 2 h ± 15 min, découpés en segments sans coupure.

Choix documentés
----------------
- Distance : grand cercle (haversine) sur la sphère de rayon moyen
  R = 6 371 008.8 m. Écart à l'ellipsoïde WGS84 < 0.5 %, soit quelques mètres
  au plus pour des pas de quelques km, négligeable devant le bruit GPS.
- Cap d'un pas : azimut initial (formule sphérique standard). Le virage au
  point t est l'écart entre le cap du pas t et celui du pas t-1, ramené dans
  (-pi, pi]. La convergence des méridiens sur un pas de 10 km à 56° N déforme
  le cap d'environ 0.002 rad : négligeable.
- Pas très court (``short_step``) : longueur < ``SHORT_STEP_M`` = 50 m. Sur le
  jeu réel (pas de 2 h), la longueur des pas a son mode à 4-8 m (pour un loup
  immobile, la distance entre deux relevés bruités suit une loi de Rayleigh
  dont le mode vaut l'écart-type sigma_d, ici environ 6 m pour les fix 3D) ;
  les pas impliquant un fix 2D sont environ deux fois plus bruités (médiane des
  pas < 100 m : 22 m contre 13 m pour 3D-3D). 50 m vaut environ 8 sigma_d
  des fix 3D et laisse de la marge pour les fix 2D et les DOP élevés : en
  dessous, le cap d'un pas est dominé par le bruit et l'angle de virage n'a
  pas de sens. Ce seuil est un paramètre (``short_m``).
- Vitesse aberrante : un relevé est un « pic » si la vitesse d'arrivée ET la
  vitesse de départ dépassent ``MAX_SPEED_KMH`` = 10 km/h (vitesses moyennes
  calculées entre relevés consécutifs, quel que soit l'intervalle). Ordre de
  grandeur : un loup qui se déplace trotte vers 8-10 km/h ; une telle vitesse
  MOYENNE soutenue sur 45 min à 2 h est un maximum plausible. La règle des
  deux vitesses (pic aller-retour) évite de supprimer un vrai déplacement
  rapide. Sur le jeu réel, la vitesse maximale observée est 8.8 km/h : cette
  étape ne retire aucun relevé (reporté tel quel).
- Heure locale : America/Edmonton via ``zoneinfo`` (heure d'été gérée, y
  compris le changement de règle canadien de 2007).
"""

from __future__ import annotations

from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from loupgris.common import TRACK_COLUMNS

EARTH_RADIUS_M = 6_371_008.8
LOCAL_TZ = ZoneInfo("America/Edmonton")
SHORT_STEP_M = 50.0
MAX_SPEED_KMH = 10.0

_RAW_COLUMNS = {
    "individual-local-identifier": "wolf_id",
    "timestamp": "timestamp",
    "location-lat": "lat",
    "location-long": "lon",
    "gps:dop": "dop",
    "gps:fix-type": "fix_type",
}

CLEANING_STEPS = (
    "invisible",            # visible == false dans Movebank
    "doublon",              # même (wolf_id, timestamp) : on garde la 1re ligne
    "coord_impossible",     # NaN, |lat| > 90, |lon| > 180, ou (0, 0)
    "vitesse_aberrante",    # pic : vitesses d'arrivée ET de départ > 10 km/h
)


# ---------------------------------------------------------------------------
# Géométrie
# ---------------------------------------------------------------------------
def haversine_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Distance de grand cercle en mètres (sphère de rayon EARTH_RADIUS_M)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def bearing_rad(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Azimut initial (rad, 0 = nord, pi/2 = est) du point 1 vers le point 2."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlmb = np.radians(np.asarray(lon2) - np.asarray(lon1))
    y = np.sin(dlmb) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dlmb)
    return np.arctan2(y, x)


def wrap_angle(x) -> np.ndarray:
    """Ramène un angle dans (-pi, pi]."""
    y = np.mod(np.asarray(x, dtype=float) + np.pi, 2 * np.pi) - np.pi
    return np.where(y == -np.pi, np.pi, y)


def _hours_since_epoch(ts: pd.Series) -> np.ndarray:
    """Heures écoulées depuis 1970-01-01 UTC (timestamps tz-aware)."""
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    return ((ts.dt.tz_convert("UTC") - epoch).dt.total_seconds() / 3600.0).to_numpy(float)


# ---------------------------------------------------------------------------
# Chargement et nettoyage
# ---------------------------------------------------------------------------
def _speed_spikes(df: pd.DataFrame, max_kmh: float) -> np.ndarray:
    """Masque des relevés « pics » (vitesses d'arrivée et de départ > max_kmh)."""
    same_prev = df["wolf_id"].eq(df["wolf_id"].shift(1)).to_numpy()
    lat, lon = df["lat"].to_numpy(), df["lon"].to_numpy()
    t = _hours_since_epoch(df["timestamp"])
    d = np.full(len(df), np.nan)
    dt = np.full(len(df), np.nan)
    if len(df) > 1:
        d[1:] = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
        dt[1:] = t[1:] - t[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        v_in = np.where(same_prev, d / 1000.0 / dt, np.nan)
    v_out = np.append(v_in[1:], np.nan)
    return (v_in > max_kmh) & (v_out > max_kmh)


def clean_tracks(df: pd.DataFrame, max_speed_kmh: float = MAX_SPEED_KMH,
                 visible: pd.Series | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nettoie des traces aux colonnes TRACK_COLUMNS + dop + fix_type.

    Étapes, dans l'ordre de ``CLEANING_STEPS`` : invisible, doublon,
    coord_impossible, vitesse_aberrante (itérée jusqu'à stabilité, car retirer
    un pic modifie les vitesses de ses voisins).

    Renvoie (df_nettoyé trié par (wolf_id, timestamp), rapport) où rapport est
    un DataFrame (index = wolf_id, colonnes = n_brut, une colonne par étape
    avec le nombre de lignes retirées, n_final).
    """
    df = df.copy()
    df["wolf_id"] = df["wolf_id"].astype(str)
    wolves = sorted(df["wolf_id"].unique(), key=_wolf_key)
    rep = pd.DataFrame(0, index=pd.Index(wolves, name="wolf_id"),
                       columns=["n_brut", *CLEANING_STEPS, "n_final"])
    rep["n_brut"] = df.groupby("wolf_id").size().reindex(wolves).fillna(0).astype(int)

    def drop(mask: np.ndarray, step: str) -> None:
        nonlocal df
        mask = np.asarray(mask, dtype=bool)
        if mask.any():
            cnt = df.loc[mask, "wolf_id"].value_counts()
            rep.loc[cnt.index, step] += cnt.to_numpy()
        df = df.loc[~mask]

    if visible is not None:
        drop(~visible.reindex(df.index).fillna(True).astype(bool).to_numpy(), "invisible")
    df = df.sort_values(["wolf_id", "timestamp"], kind="stable")
    drop(df.duplicated(["wolf_id", "timestamp"], keep="first").to_numpy(), "doublon")
    lat, lon = df["lat"].to_numpy(float), df["lon"].to_numpy(float)
    bad = (~np.isfinite(lat) | ~np.isfinite(lon) | (np.abs(lat) > 90) | (np.abs(lon) > 180)
           | ((lat == 0) & (lon == 0)))
    drop(bad, "coord_impossible")
    df = df.reset_index(drop=True)
    while True:
        spikes = _speed_spikes(df, max_speed_kmh)
        if not spikes.any():
            break
        drop(spikes, "vitesse_aberrante")
        df = df.reset_index(drop=True)
    rep["n_final"] = df.groupby("wolf_id").size().reindex(wolves).fillna(0).astype(int)
    df = df.sort_values(["wolf_id", "timestamp"], key=_sort_key, kind="stable").reset_index(drop=True)
    return df, rep


def _wolf_key(w: str):
    return (0, int(w)) if str(w).isdigit() else (1, str(w))


def _sort_key(col: pd.Series) -> pd.Series:
    if col.name == "wolf_id":
        return col.map(lambda w: int(w) if str(w).isdigit() else 10**9)
    return col


def load_latham(path: str | Path = "data/Latham Alberta Wolves.csv",
                clean: bool = True) -> pd.DataFrame:
    """Charge l'export Movebank « Latham Alberta Wolves ».

    Paramètres
    ----------
    path : chemin du CSV Movebank.
    clean : si True (défaut), applique ``clean_tracks`` (doublons, coordonnées
        impossibles, pics de vitesse > 10 km/h).

    Renvoie
    -------
    DataFrame aux colonnes ``wolf_id`` (str), ``timestamp`` (datetime64 tz-aware
    UTC), ``lat``, ``lon`` (float, degrés WGS84), ``dop`` (float), ``fix_type``
    (int, 2 = 2D, 3 = 3D), trié par (wolf_id numérique, timestamp), index
    0..n-1. Le rapport de nettoyage (lignes retirées par étape et par loup) est
    dans ``df.attrs["cleaning"]`` (DataFrame, voir ``clean_tracks``).
    """
    raw = pd.read_csv(path)
    missing = set(_RAW_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"colonnes absentes du fichier Movebank : {sorted(missing)}")
    df = raw[list(_RAW_COLUMNS)].rename(columns=_RAW_COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["wolf_id"] = df["wolf_id"].astype(str)
    df["lat"] = df["lat"].astype(float)
    df["lon"] = df["lon"].astype(float)
    df["dop"] = df["dop"].astype(float)
    df["fix_type"] = df["fix_type"].astype(int)
    visible = None
    if "visible" in raw.columns:
        visible = raw["visible"].astype(str).str.lower().isin(["true", "1"])
    if clean:
        df, rep = clean_tracks(df, visible=visible)
    else:
        df = df.sort_values(["wolf_id", "timestamp"], key=_sort_key, kind="stable").reset_index(drop=True)
        rep = None
    df = df[[*TRACK_COLUMNS, "dop", "fix_type"]]
    df.attrs["cleaning"] = rep
    return df


# ---------------------------------------------------------------------------
# Pas réguliers
# ---------------------------------------------------------------------------
STEP_COLUMNS = (
    "wolf_id", "segment_id", "step_idx", "t_start", "t_end", "dt_h",
    "lat_start", "lon_start", "lat_end", "lon_end", "step_m", "speed_m_h",
    "bearing_rad", "turn_rad", "short_step", "hour_local", "doy_local",
    "dop_start", "dop_end", "fix_type_start", "fix_type_end",
)


def make_steps(df: pd.DataFrame, dt_h: float = 2, tol_min: float = 15,
               max_dop: float | None = None, *, short_m: float = SHORT_STEP_M) -> pd.DataFrame:
    """Construit les pas réguliers (intervalle dt_h ± tol_min) et leurs segments.

    Paramètres
    ----------
    df : relevés au format de ``load_latham`` (wolf_id, timestamp UTC tz-aware,
        lat, lon, dop, fix_type ; dop / fix_type facultatifs sauf si max_dop).
    dt_h : intervalle nominal en heures (2 pour Latham).
    tol_min : tolérance en minutes, BORNES INCLUSES : un intervalle est valide
        ssi |intervalle - dt_h| <= tol_min (2 h 14 et 2 h 15 acceptés, 2 h 16
        refusé avec les valeurs par défaut).
    max_dop : si donné, les RELEVÉS de DOP > max_dop (ou DOP manquant) sont
        retirés AVANT la construction des pas ; le trou créé est donc une
        coupure (analyse de sensibilité : max_dop=6).
    short_m : seuil (m) des pas très courts (voir docstring du module).

    Définitions
    -----------
    - Un pas relie deux relevés CONSÉCUTIFS (après filtre DOP) du même loup.
      Il est valide ssi son intervalle est dans la tolérance. Seuls les pas
      valides sont renvoyés : aucun pas n'enjambe une coupure, et un relevé
      intermédiaire n'est jamais sauté (pas de rééchantillonnage).
    - Coupure = intervalle hors tolérance (ou changement de loup). Un segment
      est une suite maximale de pas valides consécutifs ; ``segment_id`` est
      un entier unique sur tout le tableau, ``step_idx`` la position (0, 1, ...)
      dans le segment.
    - ``step_m`` : distance haversine (m) ; ``speed_m_h`` = step_m / dt_h réel.
    - ``bearing_rad`` : azimut initial du pas (rad) ; NaN si le pas est court.
    - ``turn_rad`` : virage entre le pas précédent du MÊME segment et ce pas,
      dans (-pi, pi]. NaN si indéfini : premier pas du segment, ou pas
      précédent très court, ou pas courant très court (cap dominé par le bruit).
    - ``short_step`` : step_m < short_m.
    - ``hour_local`` : heure décimale de ``t_start`` en America/Edmonton
      (heure d'été comprise), dans [0, 24). ``doy_local`` : jour de l'année
      local de ``t_start``.
    - ``dop_*`` / ``fix_type_*`` : qualité des relevés de début / fin.

    Renvoie un DataFrame aux colonnes ``STEP_COLUMNS`` (t_start, t_end en UTC
    tz-aware), trié par (wolf_id, t_start), index 0..n-1.
    """
    d = df.copy()
    if max_dop is not None:
        d = d[d["dop"].le(max_dop)]
    d = d.sort_values(["wolf_id", "timestamp"], kind="stable").reset_index(drop=True)
    if "dop" not in d:
        d["dop"] = np.nan
    if "fix_type" not in d:
        d["fix_type"] = -1
    n = len(d)
    empty = pd.DataFrame({c: pd.Series(dtype=float) for c in STEP_COLUMNS})
    if n < 2:
        return empty

    wid = d["wolf_id"].astype(str).to_numpy()
    ts = d["timestamp"]
    if ts.dt.tz is None:
        raise ValueError("timestamp doit être tz-aware (UTC)")
    t_ns = np.round(_hours_since_epoch(ts) * 3.6e12).astype(np.int64)
    lat, lon = d["lat"].to_numpy(float), d["lon"].to_numpy(float)

    # Paires consécutives (i, i+1) du même loup.
    i0 = np.arange(n - 1)
    i1 = i0 + 1
    same = wid[i0] == wid[i1]
    gap_s = (t_ns[i1] - t_ns[i0]) / 1e9
    lo_s = dt_h * 3600.0 - tol_min * 60.0
    hi_s = dt_h * 3600.0 + tol_min * 60.0
    valid = same & (gap_s >= lo_s) & (gap_s <= hi_s)

    # Segments : un pas valide commence un nouveau segment si le pas
    # (i-1, i) n'est pas valide.
    prev_valid = np.concatenate([[False], valid[:-1]])
    new_seg = valid & ~prev_valid
    seg_all = np.cumsum(new_seg) - 1

    k = np.flatnonzero(valid)
    a, b = i0[k], i1[k]
    seg = seg_all[k]
    step_m = haversine_m(lat[a], lon[a], lat[b], lon[b])
    dth = gap_s[k] / 3600.0
    short = step_m < short_m
    bear = bearing_rad(lat[a], lon[a], lat[b], lon[b])
    bear = np.where(short, np.nan, bear)

    first = new_seg[k]
    prev_bear = np.concatenate([[np.nan], bear[:-1]])
    turn = wrap_angle(bear - prev_bear)
    turn = np.where(first | np.isnan(bear) | np.isnan(prev_bear), np.nan, turn)

    # step_idx : position dans le segment.
    seg_start_pos = np.flatnonzero(first)
    step_idx = np.arange(len(k)) - seg_start_pos[np.searchsorted(seg_start_pos, np.arange(len(k)), side="right") - 1]

    t_start = ts.iloc[a].dt.tz_convert("UTC").reset_index(drop=True)
    t_end = ts.iloc[b].dt.tz_convert("UTC").reset_index(drop=True)
    loc = t_start.dt.tz_convert(LOCAL_TZ)
    hour_local = (loc.dt.hour + loc.dt.minute / 60.0 + loc.dt.second / 3600.0).to_numpy()
    dop = d["dop"].to_numpy(float)
    fx = d["fix_type"].to_numpy()

    out = pd.DataFrame({
        "wolf_id": wid[a],
        "segment_id": seg.astype(int),
        "step_idx": step_idx.astype(int),
        "t_start": t_start,
        "t_end": t_end,
        "dt_h": dth,
        "lat_start": lat[a], "lon_start": lon[a], "lat_end": lat[b], "lon_end": lon[b],
        "step_m": step_m,
        "speed_m_h": step_m / dth,
        "bearing_rad": bear,
        "turn_rad": turn,
        "short_step": short.astype(bool),
        "hour_local": hour_local,
        "doy_local": loc.dt.day_of_year.to_numpy(),
        "dop_start": dop[a], "dop_end": dop[b],
        "fix_type_start": fx[a], "fix_type_end": fx[b],
    })
    # Renumérote les segments 0..S-1 dans l'ordre d'apparition.
    out["segment_id"] = pd.factorize(out["segment_id"])[0]
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Rapports descriptifs
# ---------------------------------------------------------------------------
def interval_report(df: pd.DataFrame, dt_h: float = 2, tol_min: float = 15) -> pd.DataFrame:
    """Fréquence réelle des relevés par loup (intervalles entre relevés consécutifs).

    Colonnes : n_releves, debut, fin, n_intervalles, intervalle_median_h,
    frac_2h_tol (dans dt_h ± tol), frac_court (< dt_h - tol, ex. rythme 45 min),
    frac_long (> dt_h + tol, relevés manqués ou trous).
    """
    rows = []
    for w, g in df.groupby("wolf_id", sort=False):
        t = g["timestamp"].sort_values()
        iv = t.diff().dt.total_seconds().dropna().to_numpy() / 3600.0
        lo, hi = dt_h - tol_min / 60, dt_h + tol_min / 60
        rows.append({
            "wolf_id": w, "n_releves": len(g), "debut": t.iloc[0], "fin": t.iloc[-1],
            "n_intervalles": len(iv),
            "intervalle_median_h": float(np.median(iv)) if len(iv) else np.nan,
            "frac_2h_tol": float(np.mean((iv >= lo) & (iv <= hi))) if len(iv) else np.nan,
            "frac_court": float(np.mean(iv < lo)) if len(iv) else np.nan,
            "frac_long": float(np.mean(iv > hi)) if len(iv) else np.nan,
        })
    return pd.DataFrame(rows)


def steps_report(df: pd.DataFrame, steps: pd.DataFrame) -> pd.DataFrame:
    """Nombre de pas valides, de segments et de pas courts par loup."""
    wolves = list(dict.fromkeys(df["wolf_id"]))
    g = steps.groupby("wolf_id")
    rep = pd.DataFrame(index=pd.Index(wolves, name="wolf_id"))
    rep["n_releves"] = df.groupby("wolf_id").size().reindex(wolves)
    rep["n_pas_valides"] = g.size().reindex(wolves).fillna(0).astype(int)
    rep["n_segments"] = g["segment_id"].nunique().reindex(wolves).fillna(0).astype(int)
    rep["long_segment_mediane"] = (steps.groupby(["wolf_id", "segment_id"]).size()
                                   .groupby("wolf_id").median().reindex(wolves))
    rep["frac_pas_courts"] = g["short_step"].mean().reindex(wolves)
    rep["n_virages_definis"] = g["turn_rad"].count().reindex(wolves).fillna(0).astype(int)
    return rep.reset_index()
