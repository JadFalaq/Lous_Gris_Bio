"""Tests du module supervisé (loupgris/data.py, loupgris/models.py).

Les traces construites ici sont SYNTHÉTIQUES : elles servent à vérifier des
définitions (valeurs calculées à la main), elles ne prouvent rien sur de vrais
loups. Le test sur le fichier réel est sauté s'il est absent (data/ n'est pas
versionné).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from loupgris.common import TRACK_COLUMNS
from loupgris.data import EARTH_RADIUS_M, SHORT_STEP_M, load_latham, make_steps
from loupgris.models import (FEATURES, PURGE_H, GWOMLP, Prep, bias_variance,
                             block_bootstrap_indices, build_samples, fit_predict,
                             lowo_splits, metrics, temporal_split)

pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "Latham Alberta Wolves.csv"

LAT0, LON0 = 56.0, -113.0


# ---------------------------------------------------------------------------
# Constructeurs de traces SYNTHÉTIQUES
# ---------------------------------------------------------------------------
def to_latlon(x_m, y_m):
    """Plan local (x est, y nord, mètres) -> (lat, lon) autour de (LAT0, LON0)."""
    lat = LAT0 + np.degrees(np.asarray(y_m, float) / EARTH_RADIUS_M)
    lon = LON0 + np.degrees(np.asarray(x_m, float) / (EARTH_RADIUS_M * np.cos(np.radians(LAT0))))
    return lat, lon


def synth_track(minutes, xy, wolf="S1", t0="2006-07-01 01:00", dop=None, fix_type=None):
    """Trace SYNTHÉTIQUE : relevés à t0 + minutes, positions xy (m) dans le plan local."""
    minutes = np.asarray(minutes, float)
    xy = np.asarray(xy, float)
    lat, lon = to_latlon(xy[:, 0], xy[:, 1])
    ts = pd.Timestamp(t0, tz="UTC") + pd.to_timedelta(minutes, unit="min")
    n = len(minutes)
    return pd.DataFrame({
        "wolf_id": [wolf] * n, "timestamp": pd.Series(ts), "lat": lat, "lon": lon,
        "dop": np.full(n, 3.0) if dop is None else np.asarray(dop, float),
        "fix_type": np.full(n, 3) if fix_type is None else np.asarray(fix_type, int),
    })


def path_from_moves(moves):
    """Positions cumulées à partir de déplacements (dx, dy) en mètres, départ (0, 0)."""
    return np.vstack([[0.0, 0.0], np.cumsum(np.asarray(moves, float), axis=0)])


def random_track(rng, n=300, wolf="S1", t0="2006-07-01 01:00"):
    """Trace SYNTHÉTIQUE aléatoire avec intervalles 2 h bruités et coupures."""
    gaps = rng.choice([120, 120, 120, 120, 125, 110, 240, 45, 360], size=n - 1)
    minutes = np.concatenate([[0], np.cumsum(gaps)])
    moves = rng.normal(0, 800, size=(n - 1, 2)) * rng.choice([0.01, 1.0], size=(n - 1, 1))
    return synth_track(minutes, path_from_moves(moves), wolf=wolf, t0=t0,
                       dop=rng.uniform(1.5, 10, n), fix_type=rng.choice([2, 3], n))


# ---------------------------------------------------------------------------
# API make_steps
# ---------------------------------------------------------------------------
def test_intervalle_2h14_accepte_2h16_refuse():
    # Intervalles : 2 h 14 (accepté) puis 2 h 16 (refusé).
    df = synth_track([0, 134, 134 + 136], path_from_moves([[0, 1000], [0, 1000]]))
    st = make_steps(df)
    assert len(st) == 1
    assert st["t_end"].iloc[0] - st["t_start"].iloc[0] == pd.Timedelta(minutes=134)


def test_tolerance_bornes_inclusives():
    # 2 h 15 et 1 h 45 acceptés (bornes incluses), 1 h 44 refusé.
    df = synth_track([0, 135, 135 + 105, 135 + 105 + 104],
                     path_from_moves([[0, 500]] * 3))
    st = make_steps(df)
    assert [round(x * 60) for x in st["dt_h"]] == [135, 105]
    assert list(st["segment_id"]) == [0, 0]


def test_aucun_pas_ne_traverse_une_coupure():
    # Intervalles (min) : 120, 120, 360 (coupure), 120, 45 (coupure), 120, 120.
    gaps = [120, 120, 360, 120, 45, 120, 120]
    minutes = np.concatenate([[0], np.cumsum(gaps)])
    moves = [[0, 100 * (i + 1)] for i in range(len(gaps))]   # longueurs distinctes
    df = synth_track(minutes, path_from_moves(moves))
    st = make_steps(df)
    t0 = pd.Timestamp("2006-07-01 01:00", tz="UTC")
    exp_pairs = [(0, 1), (1, 2), (3, 4), (5, 6), (6, 7)]
    got = [((a - t0) / pd.Timedelta(minutes=1), (b - t0) / pd.Timedelta(minutes=1))
           for a, b in zip(st["t_start"], st["t_end"])]
    assert got == [(minutes[i], minutes[j]) for i, j in exp_pairs]
    # Longueurs : pas i -> i+1 de longueur 100 (i+1) m ; jamais 300 m (coupure de 6 h) ni 500 m (45 min).
    np.testing.assert_allclose(st["step_m"], [100, 200, 400, 600, 700], rtol=1e-6)
    assert list(st["segment_id"]) == [0, 0, 1, 2, 2]
    assert list(st["step_idx"]) == [0, 1, 0, 0, 1]
    # Dans un segment, chaque pas commence où le précédent finit.
    for _, g in st.groupby("segment_id"):
        assert (g["t_start"].iloc[1:].to_numpy() == g["t_end"].iloc[:-1].to_numpy()).all()


def test_changement_de_loup_est_une_coupure():
    a = synth_track([0, 120], path_from_moves([[0, 1000]]), wolf="A")
    b = synth_track([240, 360], path_from_moves([[1000, 0]]), wolf="B")
    b["timestamp"] = a["timestamp"].iloc[-1] + pd.to_timedelta([120, 240], unit="min")
    st = make_steps(pd.concat([a, b], ignore_index=True))
    assert len(st) == 2
    assert list(st["wolf_id"]) == ["A", "B"]
    assert st["segment_id"].nunique() == 2


def test_distance_et_vitesse():
    df = synth_track([0, 120], path_from_moves([[0, 1000]]))
    st = make_steps(df)
    np.testing.assert_allclose(st["step_m"], [1000.0], rtol=1e-9)
    np.testing.assert_allclose(st["speed_m_h"], [500.0], rtol=1e-9)


def test_turn_nan_en_debut_de_segment_et_valeur():
    # pas : nord, est, [coupure 6 h], nord, ouest
    minutes = [0, 120, 240, 600, 720, 840]
    moves = [[0, 1000], [1000, 0], [1000, 0], [0, 1000], [-1000, 0]]
    df = synth_track(minutes, path_from_moves(moves))
    st = make_steps(df)
    assert len(st) == 4
    turn = st["turn_rad"].to_numpy()
    assert np.isnan(turn[0])                         # début du 1er segment
    assert turn[1] == pytest.approx(np.pi / 2, abs=0.02)   # nord -> est : +pi/2 (horaire)
    # Début du 2e segment : NaN, alors que le pas valide précédent (est) donnerait -pi/2.
    assert np.isnan(turn[2])
    assert turn[3] == pytest.approx(-np.pi / 2, abs=0.02)  # nord -> ouest : -pi/2
    assert list(st["segment_id"]) == [0, 0, 1, 1]


def test_turn_nan_si_pas_court():
    moves = [[0, 1000], [0, 20], [1000, 0], [0, 1000]]   # 2e pas de 20 m (< 50 m)
    df = synth_track([0, 120, 240, 360, 480], path_from_moves(moves))
    st = make_steps(df)
    assert SHORT_STEP_M == 50.0
    assert list(st["short_step"]) == [False, True, False, False]
    turn = st["turn_rad"].to_numpy()
    assert np.isnan(turn[0]) and np.isnan(turn[1]) and np.isnan(turn[2])
    assert turn[3] == pytest.approx(-np.pi / 2, abs=0.02)   # est -> nord


@pytest.mark.parametrize("utc, local_hour", [
    ("2006-07-01 19:00", 13.0),   # été 2006 : MDT = UTC-6
    ("2006-01-15 19:00", 12.0),   # hiver : MST = UTC-7
    ("2006-03-20 19:00", 12.0),   # 2006 : heure d'été à partir du 2 avril
    ("2007-03-20 19:00", 13.0),   # 2007 : heure d'été à partir du 11 mars
    ("2006-11-01 19:30", 12.5),   # 2006 : retour à MST le 29 octobre
])
def test_heure_locale(utc, local_hour):
    df = synth_track([0, 120], path_from_moves([[0, 1000]]), t0=utc)
    st = make_steps(df)
    assert st["hour_local"].iloc[0] == pytest.approx(local_hour)


def test_filtre_dop():
    df = synth_track([0, 120, 240, 360], path_from_moves([[0, 1000]] * 3), dop=[3.0, 8.0, 6.0, 3.0])
    assert len(make_steps(df)) == 3
    st6 = make_steps(df, max_dop=6)
    # Le relevé de DOP 8 est retiré : 0 -> 2 fait 4 h (coupure) ; DOP 6 conservé.
    assert len(st6) == 1
    assert st6["dop_start"].iloc[0] == 6.0 and st6["dop_end"].iloc[0] == 3.0


# ---------------------------------------------------------------------------
# API load_latham
# ---------------------------------------------------------------------------
def _write_movebank(path, rows):
    cols = ["event-id", "visible", "timestamp", "location-long", "location-lat", "gps:dop",
            "gps:fix-type", "gps:satellite-count", "sensor-type", "individual-taxon-canonical-name",
            "tag-local-identifier", "individual-local-identifier", "study-name"]
    recs = []
    for i, (vis, ts, lon, lat, dop, fx, wolf) in enumerate(rows):
        recs.append([i, vis, ts, lon, lat, dop, fx, 6, "gps", "Canis lupus", wolf, wolf, "SYNTHÉTIQUE"])
    pd.DataFrame(recs, columns=cols).to_csv(path, index=False)


def test_load_latham_nettoyage(tmp_path):
    p = tmp_path / "synth_movebank.csv"   # SYNTHÉTIQUE
    lat_far, lon_far = to_latlon(0, 30_000)
    rows = [
        # loup 2 : relevé invisible, puis doublon
        ("true", "2006-05-01 03:00:00.000", LON0, LAT0, 3.0, 3, 2),
        ("false", "2006-05-01 05:00:00.000", LON0, LAT0, 3.0, 3, 2),
        ("true", "2006-05-01 03:00:00.000", LON0, LAT0, 4.0, 3, 2),
        ("true", "2006-05-01 07:00:00.000", LON0, LAT0, 3.0, 2, 2),
        # loup 1 : coordonnée impossible, puis pic à 30 km entre deux relevés voisins (15 km/h)
        ("true", "2006-05-01 01:00:00.000", LON0, LAT0, 3.0, 3, 1),
        ("true", "2006-05-01 02:00:00.000", LON0, 95.0, 3.0, 3, 1),
        ("true", "2006-05-01 03:00:00.000", float(lon_far), float(lat_far), 3.0, 3, 1),
        ("true", "2006-05-01 05:00:00.000", LON0, LAT0, 3.0, 3, 1),
        ("true", "2006-05-01 07:00:00.000", LON0, LAT0, 3.0, 3, 1),
    ]
    _write_movebank(p, rows)
    df = load_latham(p)
    assert list(df.columns) == [*TRACK_COLUMNS, "dop", "fix_type"]
    assert str(df["timestamp"].dt.tz) == "UTC"
    assert list(df["wolf_id"]) == ["1", "1", "1", "2", "2"]
    assert df["timestamp"].iloc[0] == pd.Timestamp("2006-05-01 01:00", tz="UTC")
    rep = df.attrs["cleaning"]
    assert rep.loc["2", "invisible"] == 1 and rep.loc["2", "doublon"] == 1
    assert rep.loc["1", "coord_impossible"] == 1 and rep.loc["1", "vitesse_aberrante"] == 1
    assert rep.loc["1", "doublon"] == 0 and rep.loc["2", "vitesse_aberrante"] == 0
    assert (rep["n_brut"] - rep[["invisible", "doublon", "coord_impossible", "vitesse_aberrante"]]
            .sum(axis=1) == rep["n_final"]).all()
    assert df.loc[df["wolf_id"] == "2", "dop"].iloc[0] == 3.0   # 1re ligne du doublon gardée


@pytest.mark.skipif(not REAL.exists(), reason="fichier réel absent (data/ non versionné)")
def test_fichier_reel():
    df = load_latham(REAL)
    assert len(df) == 15159 and df["wolf_id"].nunique() == 12
    assert str(df["timestamp"].dt.tz) == "UTC"
    st = make_steps(df)
    dt_min = (st["t_end"] - st["t_start"]).dt.total_seconds() / 60
    assert dt_min.between(105, 135).all()
    for _, g in st.groupby("segment_id"):
        assert g["wolf_id"].nunique() == 1
        assert (g["t_start"].iloc[1:].to_numpy() == g["t_end"].iloc[:-1].to_numpy()).all()
    assert len(make_steps(df, max_dop=6)) < len(st)


# ---------------------------------------------------------------------------
# Échantillons, cibles et non-fuite
# ---------------------------------------------------------------------------
def test_non_fuite_modifier_le_futur():
    """OBLIGATOIRE : modifier les relevés après t0 ne change aucune variable à t <= t0."""
    rng = np.random.default_rng(0)
    df = random_track(rng, n=400)
    S = build_samples(make_steps(df))
    t0 = df["timestamp"].iloc[200]
    fut = df["timestamp"] > t0
    df2 = df.copy()
    n_f = int(fut.sum())
    df2.loc[fut, "lat"] += rng.normal(0, 0.05, n_f)
    df2.loc[fut, "lon"] += rng.normal(0, 0.05, n_f)
    df2.loc[fut, "dop"] = rng.uniform(1, 20, n_f)
    df2.loc[fut, "timestamp"] = df2.loc[fut, "timestamp"] + pd.to_timedelta(rng.integers(0, 40, n_f), unit="min")
    df2 = df2.drop(df2.index[fut.to_numpy()][::7]).sort_values("timestamp").reset_index(drop=True)
    S2 = build_samples(make_steps(df2))
    cols = [*FEATURES, "v_now", "t_info_start"]
    a = S[S["t"] <= t0].set_index("t")[cols]
    b = S2[S2["t"] <= t0].set_index("t")[cols]
    common = a.index.intersection(b.index)
    assert len(common) >= 0.9 * len(a) and len(common) > 50
    pd.testing.assert_frame_equal(a.loc[common], b.loc[common])
    # Le futur a bien changé : au moins une variable postérieure à t0 diffère.
    c = S[S["t"] > t0].set_index("t")[cols]
    d = S2[S2["t"] > t0].set_index("t")[cols]
    ci = c.index.intersection(d.index)
    assert len(ci) == 0 or not c.loc[ci].equals(d.loc[ci])


def _speed_track(speeds_m_h, gaps=None, t0="2006-07-01 01:00"):
    """Trace SYNTHÉTIQUE vers le nord avec les vitesses (m/h) données, pas de 2 h."""
    gaps = gaps or [120] * len(speeds_m_h)
    minutes = np.concatenate([[0], np.cumsum(gaps)])
    moves = [[0, v * g / 60] for v, g in zip(speeds_m_h, gaps)]
    return synth_track(minutes, path_from_moves(moves), t0=t0)


def test_cible_pas_suivant_meme_segment_et_variables_sans_coupure():
    # vitesses 100, 3000, 50 | coupure (6 h) | 800, 400, 200
    speeds = [100, 3000, 50, 999, 800, 400, 200]
    gaps = [120, 120, 120, 360, 120, 120, 120]
    S = build_samples(make_steps(_speed_track(speeds, gaps)))
    # Pas valides : 100, 3000, 50 | 800, 400, 200 ; échantillons = pas ayant un suivant.
    np.testing.assert_allclose(S["v_now"], [100, 3000, 800, 400], rtol=1e-6)
    np.testing.assert_allclose(S["v_next"], [3000, 50, 400, 200], rtol=1e-6)
    np.testing.assert_allclose(S["logv_next"], np.log1p([3000, 50, 400, 200]), rtol=1e-9)
    # Premier échantillon du 2e segment : pas de retard, fenêtre réduite à lui-même.
    r = S.iloc[2]
    assert np.isnan(r["logv_1"]) and r["has_lag1"] == 0
    assert r["logv_mean_w"] == pytest.approx(np.log1p(800), rel=1e-9)
    assert r["n_hist"] == pytest.approx(1 / 6)
    r = S.iloc[3]
    assert r["logv_1"] == pytest.approx(np.log1p(800), rel=1e-9)
    assert np.isnan(r["logv_2"])
    assert r["logv_mean_w"] == pytest.approx((np.log1p(800) + np.log1p(400)) / 2, rel=1e-9)


def test_heure_locale_des_variables():
    # Décision au relevé de fin du pas : 2006-07-01 19:00 UTC = 13:00 MDT.
    S = build_samples(make_steps(_speed_track([500, 500], t0="2006-07-01 17:00")))
    assert S["hour_sin"].iloc[0] == pytest.approx(np.sin(2 * np.pi * 13 / 24))
    assert S["hour_cos"].iloc[0] == pytest.approx(np.cos(2 * np.pi * 13 / 24))


def _toy_samples():
    """Échantillons SYNTHÉTIQUES minimaux pour tester seuils et persistance."""
    S = build_samples(make_steps(_speed_track([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 5000])))
    return S


def test_seuils_et_normalisation_appris_sur_le_train_seul():
    S = _toy_samples()     # v_next = 20, 30, ..., 100, 5000
    train, test = S.iloc[:6].copy(), S.iloc[6:].copy()
    prep = Prep().fit(train)
    v = np.array([20, 30, 40, 50, 60, 70], float)
    assert prep.q80_ == pytest.approx(np.quantile(v, 0.8), rel=1e-6)
    assert prep.tertiles_[0] == pytest.approx(np.quantile(v, 1 / 3), rel=1e-6)
    assert prep.tertiles_[1] == pytest.approx(np.quantile(v, 2 / 3), rel=1e-6)
    assert prep.mean_[FEATURES.index("logv_0")] == pytest.approx(np.log1p(np.arange(10, 70, 10)).mean(), rel=1e-6)
    # Modifier le test ne change ni les seuils ni la normalisation utilisés.
    test2 = test.copy()
    test2["v_next"] *= 100
    test2["logv_next"] = np.log1p(test2["v_next"])
    test2["logv_0"] += 5
    o1 = fit_predict("persistance", "sursaut", train, test)
    o2 = fit_predict("persistance", "sursaut", train, test2)
    np.testing.assert_array_equal(o1["label"], o2["label"])
    exp = (test["v_now"].to_numpy() > np.quantile(v, 0.8)).astype(int)
    np.testing.assert_array_equal(o1["label"], exp)
    l1 = fit_predict("lineaire", "logv", train, test)["pred"]
    l2 = fit_predict("lineaire", "logv", train, test2.assign(logv_0=test["logv_0"]))["pred"]
    np.testing.assert_allclose(l1, l2)
    m1 = fit_predict("majorite", "logv", train, test)["pred"]
    assert m1[0] == pytest.approx(np.log1p(v).mean())


def test_persistance_valeurs_a_la_main():
    S = build_samples(make_steps(_speed_track([100, 3000, 50, 800])))
    # Échantillons : v_now = 100, 3000, 50 ; cible v_next = 3000, 50, 800.
    out = fit_predict("persistance", "logv", S, S)
    np.testing.assert_allclose(out["pred"], np.log1p([100, 3000, 50]), rtol=1e-9)
    prep = Prep().fit(S)      # q80 des v_next (3000, 50, 800)
    q80 = np.quantile([3000, 50, 800], 0.8)
    o = fit_predict("persistance", "sursaut", S, S, prep)
    np.testing.assert_array_equal(o["label"], (np.array([100, 3000, 50]) > q80).astype(int))
    np.testing.assert_allclose(o["score"], [100, 3000, 50], rtol=1e-6)
    t1, t2 = np.quantile([3000, 50, 800], [1 / 3, 2 / 3])
    exp_cls = [int(v > t1) + int(v > t2) for v in (100, 3000, 50)]
    np.testing.assert_array_equal(fit_predict("persistance", "classe3", S, S, prep)["label"], exp_cls)


def test_majorite():
    S = _toy_samples()
    prep = Prep().fit(S)
    y = prep.y(S, "sursaut")
    o = fit_predict("majorite", "sursaut", S, S, prep)
    m = metrics("sursaut", y, o)
    assert m["F1"] == 0.0 and m["AUC"] == 0.5 and m["BA"] == 0.5


# ---------------------------------------------------------------------------
# Découpages
# ---------------------------------------------------------------------------
def _multi_wolf_samples(seed=1):
    rng = np.random.default_rng(seed)
    parts = [random_track(rng, n=300, wolf=w, t0=t) for w, t in
             [("A", "2006-03-01 01:00"), ("B", "2006-06-01 01:00"), ("C", "2007-01-01 01:00")]]
    return build_samples(make_steps(pd.concat(parts, ignore_index=True)))


def test_purge_temporelle():
    S = _multi_wolf_samples()
    tr, te = temporal_split(S)
    assert PURGE_H == 48.0
    assert len(np.intersect1d(tr, te)) == 0 and len(tr) > 0 and len(te) > 0
    for w in S["wolf_id"].unique():
        a = S.loc[tr][S.loc[tr, "wolf_id"] == w]
        b = S.loc[te][S.loc[te, "wolf_id"] == w]
        # Toute la fenêtre de variables d'un échantillon de test commence au moins
        # PURGE_H après la fin de la dernière cible du train.
        assert b["t_info_start_h"].min() - a["t_target_end_h"].max() >= PURGE_H
        assert a["t_h"].max() < b["t_h"].min()
    # Sans purge, des échantillons supplémentaires entrent dans le test.
    _, te0 = temporal_split(S, purge_h=0.0)
    assert len(te0) > len(te)


def test_purge_cas_construit():
    # 1 loup, décisions toutes les 2 h : t_h = 0, 2, ..., 198 (100 échantillons).
    n = 100
    t = np.arange(n) * 2.0
    S = pd.DataFrame({"wolf_id": "A", "t_h": t, "t_info_start_h": t - 2, "t_target_end_h": t + 2})
    tr, te = temporal_split(S, train_frac=0.5, purge_h=10.0)
    c = np.quantile(t, 0.5, method="lower")          # 98
    assert c == 98.0
    np.testing.assert_array_equal(tr, np.flatnonzero(t + 2 <= 98))      # t <= 96
    np.testing.assert_array_equal(te, np.flatnonzero(t - 2 >= 108))     # t >= 110


def test_leave_one_wolf_out():
    S = _multi_wolf_samples()
    seen = []
    for w, tr, te in lowo_splits(S):
        assert (S.loc[te, "wolf_id"] == w).all()
        assert (S.loc[tr, "wolf_id"] != w).all()
        assert len(tr) + len(te) == len(S)
        seen.append(w)
    assert sorted(seen) == ["A", "B", "C"]


# ---------------------------------------------------------------------------
# Bootstrap, biais-variance, MLP-GWO
# ---------------------------------------------------------------------------
def test_bootstrap_par_blocs():
    groups = np.array(["a"] * 30 + ["b"] * 7)
    idx = block_bootstrap_indices(groups, 5, np.random.default_rng(0))
    assert len(idx) == 37
    assert (groups[idx[:30]] == "a").all() and (groups[idx[30:]] == "b").all()
    # Les 30 premiers indices sont faits de blocs de 5 positions consécutives.
    blocks = idx[:30].reshape(6, 5)
    assert (np.diff(blocks, axis=1) == 1).all()


def test_biais_variance_identite_a_la_main():
    preds = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = np.array([2.0, 2.0])
    r = bias_variance(preds, y)
    assert r["perte"] == pytest.approx(1.5)
    assert r["biais2_bruit"] == pytest.approx(0.5)
    assert r["variance"] == pytest.approx(1.0)
    # Probabilités (n, K) : somme sur les classes.
    P = np.array([[[1.0, 0.0]], [[0.0, 1.0]]])
    Y = np.array([[1.0, 0.0]])
    r = bias_variance(P, Y)
    assert r["perte"] == pytest.approx(1.0)
    assert r["biais2_bruit"] == pytest.approx(0.5)
    assert r["variance"] == pytest.approx(0.5)


def test_gwo_mlp_budget_exact_et_apprend():
    rng = np.random.default_rng(0)      # données SYNTHÉTIQUES
    X = rng.normal(size=(300, 3))
    y = (X[:, 0] - 0.5 * X[:, 1] > 0).astype(int)
    m = GWOMLP("binary", hidden=4, budget=900, seed=3).fit(X, y)
    assert m.n_evals_ == 900 and len(m.history_) == 900
    assert np.all(np.diff(m.history_) <= 0)
    assert m.train_loss_ < np.log(2)
    acc = ((m.predict_proba(X)[:, 1] > 0.5) == y).mean()
    assert acc > 0.85


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_objectif_gwo_identique_a_sklearn():
    """L'objectif du MLP-GWO est celui que minimise scikit-learn (données SYNTHÉTIQUES)."""
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from loupgris.models import sklearn_mlp_vector
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    yb = (X[:, 0] > 0).astype(int)
    yr = X[:, 1] + 0.1 * rng.normal(size=200)
    for task, est, y in [("binary", MLPClassifier, yb), ("reg", MLPRegressor, yr)]:
        m = est(hidden_layer_sizes=(4,), activation="tanh", alpha=1e-2, max_iter=50,
                solver="lbfgs", random_state=0).fit(X, y)
        g = GWOMLP(task, hidden=4, alpha=1e-2)
        f = g.make_objective(X, y)
        assert f(sklearn_mlp_vector(m)) == pytest.approx(m.loss_, rel=1e-6)


# ---------------------------------------------------------------------------
# Compléments après relecture indépendante
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k0", [60, 120, 175, 230, 290])
def test_non_fuite_echantillon_a_t0_present_et_identique(k0):
    """Pour plusieurs t0 : l'échantillon dont t == t0 existe toujours et ne change pas
    quand on modifie positions, DOP et type de fix de TOUS les relevés > t0 (SYNTHÉTIQUE).
    Les temps ne sont pas modifiés, pour que la cible de t0 existe encore."""
    rng = np.random.default_rng(k0)
    n = 320
    minutes = np.arange(n) * 120.0                    # pas de coupure : chaque t0 a une cible
    moves = rng.normal(0, 800, size=(n - 1, 2))
    df = synth_track(minutes, path_from_moves(moves), dop=rng.uniform(1.5, 10, n),
                     fix_type=rng.choice([2, 3], n))
    t0 = df["timestamp"].iloc[k0]
    fut = (df["timestamp"] > t0).to_numpy()
    df2 = df.copy()
    m = int(fut.sum())
    df2.loc[fut, "lat"] += rng.normal(0, 0.05, m)
    df2.loc[fut, "lon"] += rng.normal(0, 0.05, m)
    df2.loc[fut, "dop"] = df2.loc[fut, "dop"] + 7.0
    df2.loc[fut, "fix_type"] = 5 - df2.loc[fut, "fix_type"]
    S, S2 = build_samples(make_steps(df)), build_samples(make_steps(df2))
    cols = [*FEATURES, "v_now", "t_info_start", "t"]
    a = S[S["t"] <= t0][cols].reset_index(drop=True)
    b = S2[S2["t"] <= t0][cols].reset_index(drop=True)
    assert (a["t"] == t0).sum() == 1 and (b["t"] == t0).sum() == 1
    pd.testing.assert_frame_equal(a, b)
    # La cible de l'échantillon t0 dépend bien du futur (le test est sensible).
    assert S.loc[S["t"] == t0, "v_next"].iloc[0] != S2.loc[S2["t"] == t0, "v_next"].iloc[0]


def _train_test_synth(seed=3):
    rng = np.random.default_rng(seed)
    S = build_samples(make_steps(random_track(rng, n=500)))
    k = int(0.6 * len(S))
    return S.iloc[:k].copy(), S.iloc[k:].copy()


def test_normalisation_apprise_sur_le_train_seul_variables_du_test_modifiees():
    train, test = _train_test_synth()
    test2 = test.copy()
    for c in FEATURES:
        test2[c] = test2[c] * 3.0 + 10.0
    X = train[list(FEATURES)].to_numpy(float)
    imp = np.nanmean(X, axis=0)
    imp = np.where(np.isnan(imp), 0.0, imp)
    Xi = np.where(np.isnan(X), imp, X)
    sd = Xi.std(axis=0)
    p = Prep().fit(train)
    np.testing.assert_allclose(p.mean_, Xi.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(p.std_, np.where(sd > 0, sd, 1.0), rtol=1e-12)
    # Prédictions sur les lignes du TRAIN (placées en tête du « test ») inchangées
    # quand on modifie les variables des autres lignes du test.
    for model in ("lineaire", "mlp_grad", "mlp_gwo"):
        for target in ("sursaut", "classe3", "logv"):
            o1 = fit_predict(model, target, train, pd.concat([train, test]), gwo_budget=300)
            o2 = fit_predict(model, target, train, pd.concat([train, test2]), gwo_budget=300)
            n = len(train)
            for key in ("score", "proba", "pred"):
                if key in o1:
                    np.testing.assert_allclose(o1[key][:n], o2[key][:n], rtol=1e-12, err_msg=f"{model} {target}")
            np.testing.assert_array_equal(o1.get("label", np.zeros(1))[:n], o2.get("label", np.zeros(1))[:n])


@pytest.mark.parametrize("model", ["majorite", "persistance", "lineaire", "mlp_grad", "mlp_gwo"])
def test_etiquettes_du_test_sans_effet_sur_les_predictions(model):
    """Modifier les CIBLES du test (v_next, logv_next) ne change aucune prédiction :
    seuil F1, tertiles et q80 de la persistance, constantes de la majorité viennent du train."""
    train, test = _train_test_synth(5)
    test2 = test.copy()
    test2["v_next"] = test2["v_next"][::-1].to_numpy() * 7.0 + 3000.0
    test2["logv_next"] = np.log1p(test2["v_next"])
    for target in ("sursaut", "classe3", "logv"):
        o1 = fit_predict(model, target, train, test, gwo_budget=300)
        o2 = fit_predict(model, target, train, test2, gwo_budget=300)
        for key in ("score", "proba", "pred", "label"):
            if key in o1:
                np.testing.assert_array_equal(o1[key], o2[key], err_msg=f"{model} {target} {key}")
        if "threshold" in o1:
            assert o1["threshold"] == o2["threshold"]


def test_filtre_dop_porte_sur_les_releves_pas_sur_les_pas():
    # Relevés à 0, 60, 120 min ; celui de 60 min a un DOP de 8.
    # Filtre des RELEVÉS : 0 -> 120 devient un pas valide de 2 h.
    # (Un filtre des PAS ne donnerait aucun pas : les intervalles de 1 h sont des coupures.)
    df = synth_track([0, 60, 120], path_from_moves([[0, 500], [0, 500]]), dop=[3.0, 8.0, 4.0])
    assert len(make_steps(df)) == 0
    st = make_steps(df, max_dop=6)
    assert len(st) == 1
    assert st["dop_start"].iloc[0] == 3.0 and st["dop_end"].iloc[0] == 4.0
    np.testing.assert_allclose(st["step_m"], [1000.0], rtol=1e-9)


def test_distance_haversine_de_reference_en_dur():
    """Valeurs calculées indépendamment (R = 6 371 008.8 m, vérifiées par la loi des
    cosinus sphérique), écrites en dur : rien n'est importé de data.py."""
    df = pd.DataFrame({
        "wolf_id": ["R", "R", "Q", "Q"],
        "timestamp": pd.to_datetime(["2006-02-06 19:01:55", "2006-02-06 21:01:49",
                                     "2006-02-06 19:00:00", "2006-02-06 21:00:00"], utc=True),
        "lat": [56.1950531, 56.1915843, 55.0, 56.0],
        "lon": [-113.3850349, -113.3844635, -113.0, -112.0],
        "dop": [3.0] * 4, "fix_type": [3] * 4,
    })
    st = make_steps(df).set_index("wolf_id")
    assert st.loc["R", "step_m"] == pytest.approx(387.330123, abs=1e-3)
    assert st.loc["Q", "step_m"] == pytest.approx(127789.7396, abs=1e-2)


# ---------------------------------------------------------------------------
# Chaîne de experiments/run_supervised.py (données SYNTHÉTIQUES injectées)
# ---------------------------------------------------------------------------
def _load_runner():
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_supervised", ROOT / "experiments" / "run_supervised.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def runner():
    rs = _load_runner()
    S = _multi_wolf_samples(seed=7)
    rs._S.clear()
    rs._S["tous"] = S
    rs._S["dop6"] = S
    return rs


def test_fit_task_prep_appris_sur_le_train(runner):
    S = runner._S["tous"]
    for split, fold in [("temporel", "all"), ("lowo", "B")]:
        r = runner.fit_task(("tous", split, fold, "classe3", "persistance", 0, 10))
        tr, te = runner._split("tous", split, fold)
        p = Prep().fit(S.iloc[tr])
        assert r["q80"] == p.q80_ and r["tertiles"] == p.tertiles_
        np.testing.assert_array_equal(r["y"], p.cls3(S.iloc[te]["v_next"]))
        np.testing.assert_array_equal(r["out"]["label"], p.cls3(S.iloc[te]["v_now"]))


def test_budget_gwo_transmis(runner):
    import inspect
    assert runner.CFG["full"]["gwo_budget"] == 20_000
    assert inspect.signature(fit_predict).parameters["gwo_budget"].default == 20_000
    assert {t[-1] for t in runner.build_fit_tasks(runner._S, 20_000)} == {20_000}
    assert {t[-1] for t in runner.build_bv_tasks(2, 20_000)} == {20_000}
    r = runner.fit_task(("tous", "temporel", "all", "sursaut", "mlp_gwo", 0, 77))
    assert r["n_evals"] == 77


def test_bootstrap_apparie_entre_modeles(runner):
    from loupgris.models import MODELS
    rng = np.random.default_rng(0)
    n = 300
    groups = np.repeat(["A", "B", "C"], n // 3)
    y = rng.normal(size=n)
    noise = {m: rng.normal(scale=1 + i, size=n) for i, m in enumerate(MODELS)}
    out = {m: {"pred": y + noise[m]} for m in MODELS}
    out["lineaire"] = {"pred": out["persistance"]["pred"].copy()}   # identique à la persistance
    rows = runner.boot_task(("tous", "temporel", "logv", {"groups": groups, "y": y, "out": out}, 50))
    r = [x for x in rows if x["modele"] == "lineaire" and x["metrique"] == "MAE"][0]
    # Apparié : mêmes indices pour tous les modèles, donc différence nulle à chaque tirage.
    assert r["diff_vs_persistance_ic_bas"] == 0.0 and r["diff_vs_persistance_ic_haut"] == 0.0
    r = [x for x in rows if x["modele"] == "mlp_gwo" and x["metrique"] == "MAE"][0]
    assert r["diff_vs_persistance_ic_bas"] < r["diff_vs_persistance_ic_haut"]


def test_biais_variance_seuils_geles(runner):
    S = runner._S["tous"]
    tr, te = temporal_split(S)
    p0 = Prep().fit(S.iloc[tr])
    exp_b = p0.burst(S.iloc[te]["v_now"]).astype(float)
    exp_c = np.eye(3)[p0.cls3(S.iloc[te]["v_now"])]
    q80_boot = []
    for b in range(4):
        (_, _, _, _), f = runner.bv_task(("sursaut", "persistance", "bootstrap", b, 10))
        np.testing.assert_array_equal(f, exp_b)
        (_, _, _, _), f = runner.bv_task(("classe3", "persistance", "bootstrap", b, 10))
        np.testing.assert_array_equal(f, exp_c)
        idx = block_bootstrap_indices(S.iloc[tr]["wolf_id"].to_numpy(), 12, np.random.default_rng(10_000 + b))
        q80_boot.append(Prep().fit(S.iloc[tr].iloc[idx]).q80_)
    # Le test est sensible : les rééchantillons auraient d'autres seuils.
    assert any(q != p0.q80_ for q in q80_boot)


def test_holm_a_la_main(runner):
    # Largeur d'IC 3.92 => se = 1 => z = gain.
    ver = pd.DataFrame({"decoupage": ["temporel"] * 3, "gain": [3.0, 0.5, 0.0],
                        "gain_ic_bas": [1.04, -1.46, -1.96], "gain_ic_haut": [4.96, 2.46, 1.96],
                        "gain_ic_loups_bas": np.nan, "gain_ic_loups_haut": np.nan})
    h = runner.holm_table(ver)
    from scipy.stats import norm
    p = np.array([2 * norm.sf(3.0), 2 * norm.sf(0.5), 1.0])
    np.testing.assert_allclose(h["p_approx"], p)
    np.testing.assert_allclose(h["p_holm"], [3 * p[0], min(1.0, 2 * p[1]), 1.0])  # plafonné à 1
