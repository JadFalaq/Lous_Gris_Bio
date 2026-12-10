"""Tests d'unités de loupgris/energy_real.py sur de petits CSV construits ici.

Aucun téléchargement requis. Les valeurs attendues sont calculées à la main.
"""

import json

import numpy as np
import pandas as pd
import pytest

from loupgris import energy_real as er


def _lcl_csv(path, rows):
    header = "LCLid,stdorToU,DateTime,KWH/hh (per half hour) \n"
    path.write_text(header + "".join(f"{a},{b},{c},{d}\n" for a, b, c, d in rows))
    return path


# ------------------------------------------------------------------ demi-heure kWh -> kW
def test_halfhour_kwh_to_hourly_kw_by_hand(tmp_path):
    p = _lcl_csv(tmp_path / "a.csv", [
        ("H1", "Std", "2013-06-01 10:00:00.0000000", "0.2"),
        ("H1", "Std", "2013-06-01 10:30:00.0000000", "0.3"),   # heure 10 : 0,2 + 0,3 = 0,5 kW
        ("H1", "Std", "2013-06-01 11:00:00.0000000", "0.4"),
        ("H1", "Std", "2013-06-01 11:30:00.0000000", "Null"),  # heure 11 incomplète -> NaN
        ("H1", "Std", "2013-06-01 12:00:00.0000000", "1.0"),   # heure 12 : une seule demi-heure -> NaN
        ("H1", "Std", "2013-06-01 12:17:41.0000000", "9.9"),   # hors grille : écartée
        ("H1", "Std", "2013-06-01 10:30:00.0000000", "7.0"),   # doublon : écarté
        ("H2", "ToU", "2013-06-01 10:00:00.0000000", "0.05"),
        ("H2", "ToU", "2013-06-01 10:30:00.0000000", "0.15"),  # 0,2 kW
    ])
    df, rep = er.read_lcl([p])
    assert rep["valeurs_Null"] == 1 and rep["hors_grille_30min"] == 1 and rep["doublons"] == 1
    assert str(df["time_utc"].dt.tz) == "UTC"
    h = er.halfhour_kwh_to_hourly_kw(df).set_index(["household", "time_utc"])["kw"]
    t = lambda s: pd.Timestamp(s, tz="UTC")  # noqa: E731
    assert h[("H1", t("2013-06-01 10:00"))] == pytest.approx(0.5)
    assert np.isnan(h[("H1", t("2013-06-01 11:00"))])
    assert np.isnan(h[("H1", t("2013-06-01 12:00"))])
    assert h[("H2", t("2013-06-01 10:00"))] == pytest.approx(0.2)
    # filtre de groupe tarifaire
    df_std, rep_std = er.read_lcl([p], groups=("Std",))
    assert set(df_std["household"]) == {"H1"} and rep_std["foyers"] == 1


def test_halfhour_label_end_shifts_interval():
    df = pd.DataFrame({"household": ["H"] * 2,
                       "time_utc": pd.to_datetime(["2013-06-01 10:30", "2013-06-01 11:00"], utc=True),
                       "kwh": [0.25, 0.75]})
    # Fin de demi-heure : 10:30 couvre [10:00, 10:30), 11:00 couvre [10:30, 11:00) -> heure 10 = 1,0 kW
    h = er.halfhour_kwh_to_hourly_kw(df, label="end")
    assert len(h) == 1 and h["kw"].iloc[0] == pytest.approx(1.0)
    assert h["time_utc"].iloc[0] == pd.Timestamp("2013-06-01 10:00", tz="UTC")
    # Début de demi-heure : deux heures différentes, chacune incomplète
    h2 = er.halfhour_kwh_to_hourly_kw(df, label="start")
    assert h2["kw"].isna().all()


# ------------------------------------------------------------------ minutes kW -> kW horaire
def test_minute_kw_to_hourly_mean():
    idx = pd.date_range("2007-01-01 00:00", periods=120, freq="min")
    v = np.r_[np.full(30, 1.0), np.full(30, 3.0), np.arange(60, dtype=float)]
    s = pd.Series(v, index=idx)
    h = er.minute_kw_to_hourly_kw(s)
    assert h.iloc[0] == pytest.approx(2.0)          # (30*1 + 30*3) / 60
    assert h.iloc[1] == pytest.approx(29.5)         # moyenne de 0..59
    s2 = s.copy()
    s2.iloc[5] = np.nan
    h2 = er.minute_kw_to_hourly_kw(s2)
    assert np.isnan(h2.iloc[0]) and h2.iloc[1] == pytest.approx(29.5)
    assert er.minute_kw_to_hourly_kw(s2, min_count=59).iloc[0] == pytest.approx((29 * 1 + 30 * 3) / 59)


# ------------------------------------------------------------------ fuseaux
def test_timezone_conversion_by_hand():
    utc = pd.to_datetime(["2013-01-15 12:00", "2013-06-15 12:00", "2013-07-20 12:00"], utc=True)
    lon = er.to_local(utc, er.LONDON_TZ)
    assert list(lon.hour) == [12, 13, 13]            # GMT l'hiver, BST (UTC+1) l'été
    casa = er.to_local(utc, er.CASA_TZ)
    # 2013 au Maroc (IANA) : UTC+0 en janvier, UTC+1 le 15/06, UTC+0 pendant le ramadan (20/07)
    assert list(casa.hour) == [12, 13, 12]
    # horodatage naïf interprété comme UTC
    assert er.to_local(pd.to_datetime(["2023-06-01 00:00"]), er.CASA_TZ).hour[0] == 1


# ------------------------------------------------------------------ journée de 24 pas
def test_daily_profiles_24_steps_and_dst_days_excluded():
    t = pd.date_range("2013-03-30 00:00", "2013-04-02 00:00", freq="h", tz="UTC", inclusive="left")
    v = np.arange(len(t), dtype=float)
    d = er.daily_profiles(t, v, er.LONDON_TZ)
    dates = [str(x) for x in d.index]
    # 30/03 : 24 h GMT ; 31/03 : 23 h locales (passage à l'heure d'été) -> exclu ;
    # 01/04 : 24 h BST complètes ; 02/04 : incomplet (finit à 00:59 locale) -> exclu.
    assert dates == ["2013-03-30", "2013-04-01"]
    assert d.shape[1] == 24 and list(d.columns) == list(range(24))
    # 01/04 00:00 BST = 31/03 23:00 UTC, c'est-à-dire l'indice 47 de la série
    assert d.loc[pd.Timestamp("2013-04-01").date(), 0] == 47
    assert d.loc[pd.Timestamp("2013-03-30").date(), 23] == 23
    # Journée d'automne (25 h locales) exclue aussi
    t2 = pd.date_range("2013-10-26 23:00", "2013-10-28 00:00", freq="h", tz="UTC", inclusive="left")
    d2 = er.daily_profiles(t2, np.ones(len(t2)), er.LONDON_TZ)
    assert len(t2) == 25 and len(d2) == 0
    # Une valeur manquante invalide la journée
    v3 = v.copy()
    v3[5] = np.nan
    d3 = er.daily_profiles(t, v3, er.LONDON_TZ)
    assert [str(x) for x in d3.index] == ["2013-04-01"]


def test_daily_profiles_with_keys():
    t = pd.date_range("2013-06-01", periods=24, freq="h", tz="UTC")
    times = t.append(t)
    keys = ["A"] * 24 + ["B"] * 24
    vals = np.r_[np.ones(24), 2 * np.ones(24)]
    d = er.daily_profiles(times, vals, "UTC", keys=keys)
    assert d.shape == (2, 24)
    assert d.loc[("B", pd.Timestamp("2013-06-01").date())].sum() == pytest.approx(48)


# ------------------------------------------------------------------ PV
def test_read_pvgis_and_scaling(tmp_path):
    hourly = [{"time": f"20130601:{h:02d}09", "P": 100.0 * h, "G(i)": 0.0, "H_sun": 0.0,
               "T2m": 20.0, "WS10m": 1.0, "Int": 0.0} for h in range(24)]
    js = {"inputs": {"pv_module": {"peak_power": 2.0}}, "outputs": {"hourly": hourly}}
    p = tmp_path / "pv.json"
    p.write_text(json.dumps(js))
    s, meta = er.read_pvgis(p)
    # P = 1200 W pour 2 kWc à 12:09 UTC -> 0,6 kW par kWc, rangé à 12:00 UTC
    assert s[pd.Timestamp("2013-06-01 12:00", tz="UTC")] == pytest.approx(0.6)
    assert meta["pv_module"]["peak_power"] == 2.0
    prof = np.array([0, 0.25, 0.5, 0.0])
    assert np.allclose(er.scale_pv(prof, 40.0), [0, 10, 20, 0])
    assert np.allclose(er.scale_pv(prof, 0.0), 0.0)
    with pytest.raises(ValueError):
        er.scale_pv(prof, -1.0)


# ------------------------------------------------------------------ agrégation et scénario
def test_aggregate_n_households():
    m = np.vstack([np.full(24, 0.5), np.arange(24, dtype=float), np.ones(24)])
    agg = er.aggregate(m)
    assert agg[0] == pytest.approx(1.5) and agg[23] == pytest.approx(24.5)
    assert agg.sum() == pytest.approx(0.5 * 24 + 276 + 24)
    with pytest.raises(ValueError):
        er.aggregate(np.ones((3, 23)))


def _toy_profiles():
    day1, day2 = pd.Timestamp("2013-06-01").date(), pd.Timestamp("2013-06-02").date()
    idx = pd.MultiIndex.from_tuples([(f"H{k}", day1) for k in range(5)] + [("H0", day2)],
                                    names=["key", "date"])
    load = pd.DataFrame([[float(k)] * 24 for k in range(5)] + [[9.0] * 24], index=idx,
                        columns=range(24))
    pv = pd.DataFrame([np.r_[np.zeros(12), np.full(12, 0.5)]], index=[day1], columns=range(24))
    return load, pv, day1, day2


def test_build_day_sum_and_reproducibility():
    load, pv, day1, day2 = _toy_profiles()
    a = er.build_day(load, pv, day1, n=3, pv_kwp=10.0, rng=np.random.default_rng(7))
    b = er.build_day(load, pv, day1, n=3, pv_kwp=10.0, rng=np.random.default_rng(7))
    assert a.households == b.households and len(set(a.households)) == 3
    expected = sum(int(h[1:]) for h in a.households)
    assert np.allclose(a.load, expected)
    assert np.allclose(a.solar, np.r_[np.zeros(12), np.full(12, 5.0)])
    assert a.load.shape == (24,) and a.solar.shape == (24,)
    assert er.eligible_dates(load, pv, n=3) == [day1]
    with pytest.raises(ValueError):
        er.build_day(load, pv, day1, n=6, pv_kwp=1.0, rng=np.random.default_rng(0))
    with pytest.raises(ValueError):
        er.build_day(load, pv, day2, n=1, pv_kwp=1.0, rng=np.random.default_rng(0))


def test_season():
    assert list(er.season(["2013-01-10", "2013-04-10", "2013-07-10", "2013-10-10", "2013-12-01"])) \
        == ["DJF", "MAM", "JJA", "SON", "DJF"]


# ================================================================== problème d'optimisation
B, S = er.BUY_PRICE, er.SELL_PRICE


def _toy_problem(k: int = 0):
    """Petits scénarios construits (kW) : charge du soir, solaire de midi."""
    h = np.arange(24, dtype=float)
    load = 40 + 25 * np.exp(-0.5 * ((h - 19) / 2.0) ** 2) + 3 * k
    solar = np.where((h >= 7) & (h <= 18), (90 - 15 * k) * np.sin(np.pi * (h - 6) / 13), 0.0)
    return er.make_problem(load, solar, seed=k)


def test_self_consumption_cost_by_hand():
    load = np.ones(24)
    solar = np.zeros(24)
    solar[0] = 3.0                                   # net = -2 à t = 0, +1 ailleurs
    sc = er.make_problem(load, solar)
    assert er.cost(np.zeros(24), sc) == pytest.approx(23 * 1.07689 - 2 * 0.18)   # 24,40847
    p = np.zeros(24)
    p[0], p[1] = 2.0, -1.0                           # surplus stocké puis consommé
    assert er.cost(p, sc) == pytest.approx(22 * 1.07689)
    assert er.penalized(p, sc) == pytest.approx(22 * 1.07689)                     # E_24 = 100,847 >= 100
    q = np.zeros(24)
    q[0] = -10.0                                     # décharge vers le réseau : g_0 = -12 ; déficit final
    deficit = 10 / 0.95
    assert er.cost(q, sc) == pytest.approx(23 * 1.07689 - 12 * 0.18)
    assert er.penalized(q, sc) == pytest.approx(23 * 1.07689 - 12 * 0.18 + 50 * deficit)
    assert er.cost(p, sc, "B") == pytest.approx(22 * 1.07689 + 0.0036 * (4 + 1))
    # deux chemins de calcul : make_objective (optimiseurs) == penalized (évaluation)
    rng = np.random.default_rng(3)
    for _ in range(20):
        x = rng.uniform(-50, 50, 24)
        for v in ("A", "B"):
            assert er.make_objective(sc, v)(x) == pytest.approx(float(er.penalized(x, sc, v)), rel=1e-12)
            assert er.make_objective(sc, v, shift=20.0)(x + 20.0) == pytest.approx(float(er.penalized(x, sc, v)))


def test_end_to_end_units_dynamics_greedy(tmp_path):
    # 2 foyers, 0,25 kWh par demi-heure toute la journée -> 0,5 kW chacun -> 1 kW au total
    rows = []
    for hh in ("H1", "H2"):
        for k in range(48):
            t = pd.Timestamp("2013-01-15") + pd.Timedelta(minutes=30 * k)
            rows.append((hh, "Std", t.strftime("%Y-%m-%d %H:%M:%S.0000000"), "0.25"))
    df, _ = er.read_lcl([_lcl_csv(tmp_path / "l.csv", rows)])
    hourly = er.halfhour_kwh_to_hourly_kw(df)
    load = er.daily_profiles(hourly["time_utc"], hourly["kw"], er.LONDON_TZ, keys=hourly["household"])
    # PV : 1000 W pour 1 kWc de 10 h à 13 h UTC, 2 kWc -> 2 kW (janvier 2013 : Casablanca = UTC+0)
    hourly_pv = [{"time": f"20130115:{h:02d}09", "P": 1000.0 if 10 <= h <= 13 else 0.0} for h in range(24)]
    p = tmp_path / "pv.json"
    p.write_text(json.dumps({"inputs": {"pv_module": {"peak_power": 1.0}}, "outputs": {"hourly": hourly_pv}}))
    pv_utc, _ = er.read_pvgis(p)
    pv = er.daily_profiles(pv_utc.index, pv_utc.to_numpy(), er.CASA_TZ)
    day = er.build_day(load, pv, pd.Timestamp("2013-01-15").date(), n=2, pv_kwp=2.0, rng=np.random.default_rng(0))
    assert np.allclose(day.load, 1.0)
    assert np.allclose(day.solar, np.where((np.arange(24) >= 10) & (np.arange(24) <= 13), 1.0 * 2.0, 0.0))
    sc = er.make_problem(day.load, day.solar)
    net = 1.0 - day.solar                             # -1 de 10 h à 13 h, +1 ailleurs
    assert np.allclose(sc.net, net)
    assert er.cost(np.zeros(24), sc) == pytest.approx(20 * B - 4 * S)
    # règle gloutonne calculée à la main : réserve F = 100 - 0,95*4 = 96,2 avant midi
    g = er.greedy_rule(sc)
    exp = np.zeros(24)
    exp[0:3] = -1.0
    exp[3] = -(100 - 3 / 0.95 - 96.2) * 0.95          # -0,61
    exp[10:14] = 1.0
    assert np.allclose(g, exp)
    E = en_soc = er.en.soc(g, sc)
    assert E[2] == pytest.approx(100 - 3 / 0.95) and E[3] == pytest.approx(96.2)
    assert E[13] == pytest.approx(100.0) and en_soc[-1] == pytest.approx(100.0)
    assert er.en.is_feasible(g, sc)
    assert er.cost(g, sc) == pytest.approx((0.39 + 6 + 10) * B)
    # unités : la puissance soutirée est en kW sur 1 h = kWh ; bilan énergétique
    gr = er.en.grid(g, sc)
    assert gr.sum() == pytest.approx(day.load.sum() - day.solar.sum() + g.sum())


@pytest.mark.parametrize("k", [0, 1, 2])
def test_slsqp_cdeg0_matches_linprog(k):
    sc = _toy_problem(k)
    lp = er.solve_lp(sc)
    sq = er.solve_slsqp(sc, lp.p, c_deg=0.0)
    assert er.en.is_feasible(lp.p, sc)
    assert sq.cost == pytest.approx(lp.cost, abs=1e-4, rel=1e-6)
    # le démarrage « solution_A » rend déjà le coût linprog : on exige que les démarrages
    # qui en sont loin (p = 0, règle gloutonne) l'atteignent aussi, ce qui teste l'objectif SLSQP
    for start in ("zero", "regle_gloutonne", "demi_solution_A"):
        assert sq.info["per_start"][start]["obj"] == pytest.approx(lp.cost, abs=1e-4, rel=1e-6), start
    # en version B, c_deg > 0 : SLSQP ne fait pas pire que la solution A évaluée en B
    sqb = er.solve_slsqp(sc, lp.p)
    assert sqb.cost <= float(er.penalized(lp.p, sc, "B")) + 1e-6


def test_greedy_feasible_and_lp_lower_bound():
    for k in range(3):
        sc = _toy_problem(k)
        lp = er.solve_lp(sc)
        g = er.greedy_rule(sc)
        assert er.en.is_feasible(g, sc)
        for p in (g, np.zeros(24)):
            assert float(er.penalized(p, sc)) >= lp.cost - 1e-7


def test_linprog_below_every_algorithm_small_budget():
    sc = _toy_problem(1)
    lp = er.solve_lp(sc)
    for algo in er.ALGOS_STOCH:
        for v in ("A",):
            r = er.run_algorithm(algo, sc, v, seed=5, budget=600)
            assert r["n_evals"] == 600
            assert r["objectif"] >= lp.cost - 1e-7
            assert r["best_f"] == pytest.approx(r["objectif"])
    r = er.run_algorithm("GWO", sc, "A", seed=5, budget=600, shifted=True)
    assert r["objectif"] >= lp.cost - 1e-7 and r["best_f"] == pytest.approx(r["objectif"])


def test_reproducibility_and_identical_scenarios():
    sc = _toy_problem(2)
    a = er.run_algorithm("GWO", sc, "B", seed=11, budget=300)
    b = er.run_algorithm("GWO", sc, "B", seed=11, budget=300)
    assert np.array_equal(a["p"], b["p"]) and a["objectif"] == b["objectif"]
    fps = {er.run_algorithm(al, sc, "A", seed=0, budget=60)["scenario"] for al in er.ALGOS_STOCH}
    assert fps == {er.fingerprint(sc)}
    load, pv, day1, _ = _toy_profiles()
    d1 = er.build_day(load, pv, day1, 3, 10.0, np.random.default_rng((er.PLAN_SEED, 4)))
    d2 = er.build_day(load, pv, day1, 3, 10.0, np.random.default_rng((er.PLAN_SEED, 4)))
    assert er.fingerprint(er.make_problem(d1.load, d1.solar)) == er.fingerprint(er.make_problem(d2.load, d2.solar))


def test_draw_dates_by_season():
    dates = pd.date_range("2012-01-01", "2013-12-31", freq="D").date
    idx = pd.MultiIndex.from_product([[f"H{k}" for k in range(3)], dates])
    load = pd.DataFrame(1.0, index=idx, columns=range(24))
    pv = pd.DataFrame(0.5, index=dates, columns=range(24))
    d = er.draw_dates(load, pv, n=3)
    assert len(d) == 30 and len(set(d)) == 30 and d == sorted(d)
    assert pd.Series(er.season(d)).value_counts().to_dict() == {"DJF": 8, "SON": 8, "MAM": 7, "JJA": 7}
    assert d == er.draw_dates(load, pv, n=3)


@pytest.mark.parametrize("k", [0, 1, 2])
def test_slsqp_version_b_starts_agree_and_cdeg_counts(k):
    """Version B (c_deg = 0,0036) : les 4 démarrages concordent (problème convexe) et
    l'optimum est strictement meilleur que la solution A évaluée en B (c_deg compte)."""
    sc = _toy_problem(k)
    lp = er.solve_lp(sc)
    sq = er.solve_slsqp(sc, lp.p)
    objs = np.array([v["obj"] for v in sq.info["per_start"].values()])
    assert len(objs) == 4
    assert objs.max() - objs.min() <= 1e-6
    assert sq.cost < float(er.penalized(lp.p, sc, "B")) - 1.0
    assert sq.cost == pytest.approx(float(er.penalized(sq.p, sc, "B")))
    # avec c_deg = 0, les mêmes démarrages redonnent le coût A (contrôle croisé)
    assert er.solve_slsqp(sc, lp.p, c_deg=0.0).cost == pytest.approx(lp.cost, abs=1e-4, rel=1e-6)


def test_load_all_summer_day_local_time(tmp_path):
    """Pipeline complet (load_all) sur un jour d'été construit : la charge passe à l'heure de
    Londres (BST = UTC+1) et le PV à l'heure de Casablanca (15/06/2013 : UTC+1)."""
    import gzip

    (tmp_path / "lcl").mkdir()
    (tmp_path / "pvgis").mkdir()
    lines = ["LCLid,stdorToU,DateTime,KWH/hh (per half hour) "]
    t0 = pd.Timestamp("2013-06-14 00:00")
    for k in range(3 * 48):                                    # 14, 15, 16 juin, en UTC
        t = t0 + pd.Timedelta(minutes=30 * k)
        lines.append(f"H1,Std,{t:%Y-%m-%d %H:%M:%S}.0000000,{0.5 * t.hour:.3f}")   # 1 h UTC -> kW = heure UTC
    with gzip.open(tmp_path / "lcl" / "LCL-June2015v2_0.csv.gz", "wt") as g:
        g.write("\n".join(lines) + "\n")
    hourly = [{"time": f"{d:%Y%m%d}:{h:02d}09", "P": 10.0 * h} for d in pd.date_range("2013-06-14", "2013-06-16")
              for h in range(24)]                              # P (W pour 1 kWc) = 10 x heure UTC
    js = {"inputs": {"pv_module": {"peak_power": 1.0}}, "outputs": {"hourly": hourly}}
    (tmp_path / "pvgis" / "pvgis_casablanca_2011_2014_1kWp.json").write_text(json.dumps(js))
    load, pv, info = er.load_all(tmp_path)
    day = pd.Timestamp("2013-06-15").date()
    local_h = np.arange(24)
    utc_h = (local_h - 1) % 24                                 # heure locale h = heure UTC h - 1
    assert np.allclose(load.loc[("H1", day)].to_numpy(), utc_h)
    assert np.allclose(pv.loc[day].to_numpy(), 10.0 * utc_h / 1000.0)
    assert info["lcl"]["foyers"] == 1


def test_draw_dates_fixed_seed_values():
    """La graine du plan (20261204) fixe les dates tirées sur un calendrier construit."""
    assert er.PLAN_SEED == 20261204
    dates = pd.date_range("2012-01-01", "2013-12-31", freq="D").date
    idx = pd.MultiIndex.from_product([[f"H{k}" for k in range(3)], dates])
    load = pd.DataFrame(1.0, index=idx, columns=range(24))
    pv = pd.DataFrame(0.5, index=dates, columns=range(24))
    expected = ["2012-02-05", "2012-02-08", "2012-02-23", "2012-03-11", "2012-03-30", "2012-05-27",
                "2012-05-29", "2012-06-02", "2012-07-21", "2012-10-25", "2012-11-12", "2012-11-30",
                "2012-12-03", "2012-12-20", "2013-02-23", "2013-04-18", "2013-05-09", "2013-05-27",
                "2013-06-03", "2013-06-13", "2013-08-12", "2013-08-26", "2013-08-28", "2013-09-01",
                "2013-09-14", "2013-09-22", "2013-10-07", "2013-11-16", "2013-12-02", "2013-12-03"]
    assert [str(d) for d in er.draw_dates(load, pv, n=3)] == expected
