"""Tests de l'application énergie (données SYNTHÉTIQUES).

Ils vérifient la DÉFINITION du problème (results/energy/NOTES.md, plan fixé
avant exécution) : dynamique de la batterie calculée à la main, signe de p_t,
bornes, niveau final, coût par deux chemins, référence linprog, réécriture
décalée, reproductibilité. Les valeurs attendues sont écrites en dur (0,95 ;
0,05 ; 10 ; 200 kWh ; 50 kW) et non relues dans le module testé.
"""

from __future__ import annotations

import numpy as np
import pytest

from loupgris import energy as en

ETA = 0.95
LAM = 10.0
SELL = 0.05


def _buy():
    return np.array([0.08] * 7 + [0.15] * 11 + [0.25] * 4 + [0.15] * 2)


def _flat_scenario(solar_at=None):
    """Scénario construit à la main : charge 40 kW, solaire nul sauf une heure."""
    load = np.full(24, 40.0)
    solar = np.zeros(24)
    if solar_at is not None:
        solar[solar_at[0]] = solar_at[1]
    return en.Scenario(seed=-1, load=load, solar=solar, cloud=1.0)


def _loop_penalized(p, sc, version):
    """Réécriture indépendante, par boucle explicite, de l'objectif pénalisé."""
    buy = _buy()
    E = 100.0
    c = 0.0
    viol = 0.0
    for t in range(24):
        g = sc.load[t] - sc.solar[t] + p[t]
        if g > 0:
            c += buy[t] * g
        else:
            c -= SELL * (-g)
        if version == "B":
            c += 0.0005 * p[t] ** 2
        if p[t] > 0:
            E += ETA * p[t]
        else:
            E -= (-p[t]) / ETA
        viol += max(0.0, 20.0 - E) + max(0.0, E - 180.0)
    viol += max(0.0, 100.0 - E)
    return c + LAM * viol


# ------------------------------------------------------------------ définition
def test_tarif_et_parametres():
    np.testing.assert_allclose(en.tariff(), _buy())
    sc = en.make_scenario(0)
    assert sc.e0 == 100.0 and sc.e_min == 20.0 and sc.e_max == 180.0 and sc.pmax == 50.0


def test_dynamique_cas_main():
    sc = _flat_scenario()
    p = np.zeros(24)
    p[:4] = [50.0, -50.0, 20.0, -19.0]
    E = en.soc(p, sc)
    attendu = [100 + 0.95 * 50,
               100 + 0.95 * 50 - 50 / 0.95,
               100 + 0.95 * 50 - 50 / 0.95 + 0.95 * 20,
               100 + 0.95 * 50 - 50 / 0.95 + 0.95 * 20 - 19 / 0.95]
    np.testing.assert_allclose(E[:4], attendu, rtol=0, atol=1e-12)
    np.testing.assert_allclose(E[:4], [147.5, 94.86842105263158, 113.86842105263158, 93.86842105263158])
    np.testing.assert_allclose(E[4:], E[3])


def test_signe_de_p():
    sc = _flat_scenario()
    p = np.zeros(24)
    p[3] = 10.0                     # charge à 3 h, heure creuse
    g = en.grid(p, sc)
    assert g[3] == pytest.approx(50.0)            # on soutire plus au réseau
    assert en.soc(p, sc)[3] == pytest.approx(109.5)
    assert en.cost(p, sc, "A") - en.cost(np.zeros(24), sc, "A") == pytest.approx(0.08 * 10)
    p[3] = -10.0                    # décharge
    assert en.grid(p, sc)[3] == pytest.approx(30.0)
    assert en.soc(p, sc)[3] == pytest.approx(100 - 10 / 0.95)


def test_cout_main_avec_revente():
    sc = _flat_scenario(solar_at=(12, 100.0))     # g_12 = -60 : revente
    c0 = en.cost(np.zeros(24), sc, "A")
    attendu = float(np.sum(_buy() * 40.0)) - 0.15 * 40.0 - SELL * 60.0
    assert c0 == pytest.approx(attendu)
    p = np.zeros(24)
    p[12] = 30.0                    # on absorbe 30 kW de surplus : g = -30
    assert en.cost(p, sc, "A") == pytest.approx(attendu + SELL * 30.0)
    assert en.cost(p, sc, "B") == pytest.approx(attendu + SELL * 30.0 + 0.0005 * 900)


def test_bornes_et_contraintes():
    sc = _flat_scenario()
    p = np.zeros(24)
    p[:3] = 50.0                    # 147.5, 195, 242.5 : dépasse 180
    E = en.soc(p, sc)
    low, high, final = en.violation_terms(p, sc)
    np.testing.assert_allclose(high[:3], [0.0, 15.0, 62.5])
    np.testing.assert_allclose(high[3:], 62.5)
    assert low.sum() == 0 and final == 0
    assert not en.is_feasible(p, sc)
    q = np.zeros(24)
    q[:2] = -50.0                   # 100 - 52.63 - 52.63 = -5.26 < 20
    low, high, final = en.violation_terms(q, sc)
    assert low[1] == pytest.approx(20.0 - (100 - 2 * 50 / 0.95))
    assert final == pytest.approx(2 * 50 / 0.95)
    assert not en.is_feasible(q, sc)
    assert en.is_feasible(np.zeros(24), sc)
    # pénalité linéaire lambda = 10
    v = en.violation(p, sc)
    assert v == pytest.approx(15.0 + 62.5 * 22)
    assert en.penalized(p, sc, "A") == pytest.approx(en.cost(p, sc, "A") + 10.0 * v)


def test_niveau_final_contraint():
    sc = _flat_scenario()
    p = np.zeros(24)
    p[:4] = [50.0, -50.0, 20.0, -19.0]          # E_24 = 93.868 < E_0 = 100
    deficit = 100.0 - 93.86842105263158
    assert en.violation(p, sc) == pytest.approx(deficit)
    assert en.max_violation(p, sc) == pytest.approx(deficit)
    assert not en.is_feasible(p, sc)
    assert en.penalized(p, sc, "A") == pytest.approx(en.cost(p, sc, "A") + 10.0 * deficit)
    f = en.make_objective(sc, "A")
    assert f(p) == pytest.approx(en.cost(p, sc, "A") + 10.0 * deficit)
    for seed in (0, 1):
        sc = en.make_scenario(seed)
        assert en.soc(en.solve_lp(sc).p, sc)[-1] >= 100.0 - 1e-6


@pytest.mark.parametrize("version", ["A", "B"])
def test_cout_deux_chemins(version):
    rng = np.random.default_rng(123)
    for seed in (0, 7):
        sc = en.make_scenario(seed)
        P = rng.uniform(-50, 50, size=(20, 24))
        P[0] = 0.0
        P[1] = en.solve_lp(sc).p
        vec = en.penalized(P, sc, version)
        f = en.make_objective(sc, version)
        for i in range(P.shape[0]):
            ref = _loop_penalized(P[i], sc, version)
            assert vec[i] == pytest.approx(ref, rel=1e-12, abs=1e-9)
            assert f(P[i]) == pytest.approx(ref, rel=1e-12, abs=1e-9)


# ------------------------------------------------------------------ références
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_linprog_reference(seed):
    sc = en.make_scenario(seed)
    lp = en.solve_lp(sc)
    p = lp.p
    E = en.soc(p, sc)
    assert np.all(np.abs(p) <= 50.0 + 1e-9)
    assert np.all(E >= 20.0 - 1e-6) and np.all(E <= 180.0 + 1e-6) and E[-1] >= 100.0 - 1e-6
    assert en.is_feasible(p, sc)
    assert lp.info["simultane_max"] <= 1e-9          # pas de charge et décharge simultanées
    assert lp.cost == pytest.approx(lp.solver_obj, rel=1e-9, abs=1e-7)
    assert _loop_penalized(p, sc, "A") == pytest.approx(lp.solver_obj, rel=1e-9, abs=1e-7)
    # Référence <= toute autre solution (version A), petits budgets.
    budget = 1500
    for algo in en.ALGOS_STOCH:
        r = en.run_algorithm(algo, "A", seed, budget)
        assert r["n_evals"] == budget
        assert lp.cost <= r["objectif"] + 1e-7
        assert r["best_f"] == pytest.approx(r["objectif"], rel=1e-12, abs=1e-9)
    for p_other in (en.simple_rule(sc), en.no_battery(sc)):
        assert lp.cost <= en.penalized(p_other, sc, "A") + 1e-7
    # SLSQP (version B) : réalisable, pas pire que ses démarrages ni que la solution A.
    sq = en.solve_slsqp(sc, p)
    assert en.is_feasible(sq.p, sc)
    assert sq.cost <= en.penalized(p, sc, "B") + 1e-7
    assert sq.cost <= en.penalized(np.zeros(24), sc, "B") + 1e-7
    assert sq.cost >= lp.cost - 1e-7                 # coût B >= coût A >= optimum A


def test_regles_simples():
    for seed in (0, 3):
        sc = en.make_scenario(seed)
        r = en.simple_rule(sc)
        assert en.is_feasible(r, sc)
        E = en.soc(r, sc)
        assert E[6] == pytest.approx(180.0)            # pleine après les heures creuses
        assert E[-1] == pytest.approx(100.0)
        assert np.all(r[7:18] == 0) and np.all(r[22:] == 0)
        assert np.all(r[18:22] <= 0)
        assert np.all(en.no_battery(sc) == 0)


# ------------------------------------------------------------------ reproductibilité
def test_reproductibilite_par_graine():
    a, b, c = en.make_scenario(5), en.make_scenario(5), en.make_scenario(6)
    np.testing.assert_array_equal(a.load, b.load)
    np.testing.assert_array_equal(a.solar, b.solar)
    assert not np.array_equal(a.load, c.load)
    assert 0.3 <= a.cloud <= 1.0
    r1 = en.run_algorithm("GWO", "A", 5, 600)
    r2 = en.run_algorithm("GWO", "A", 5, 600)
    np.testing.assert_array_equal(r1["p"], r2["p"])
    assert r1["best_f"] == r2["best_f"]


def test_scenarios_identiques_entre_algorithmes():
    seed = 4
    prints = {en.run_algorithm(a, v, seed, 300)["scenario"] for a in en.ALGOS_STOCH for v in ("A", "B")}
    prints.add(en.run_algorithm("GWO", "A", seed, 300, shifted=True)["scenario"])
    assert prints == {en.scenario_fingerprint(en.make_scenario(seed))}
    # générateur du scénario distinct de celui de l'algorithme (default_rng(seed))
    algo_rng = np.random.default_rng(seed)
    assert en.make_scenario(seed).cloud != pytest.approx(0.3 + 0.7 * algo_rng.random())


def test_reecriture_decalee_equivalente():
    sc = en.make_scenario(2)
    lo, hi = en.shifted_bounds(sc)
    assert (lo, hi) == pytest.approx((-30.0, 70.0))
    rng = np.random.default_rng(0)
    for version in ("A", "B"):
        f = en.make_objective(sc, version)
        g = en.make_objective(sc, version, shift=20.0)
        for _ in range(20):
            p = rng.uniform(-50, 50, 24)
            assert g(p + 20.0) == pytest.approx(f(p), rel=1e-12, abs=1e-9)
        assert g(np.full(24, 20.0)) == pytest.approx(f(np.zeros(24)))
    r = en.run_algorithm("PSO", "A", 2, 600, shifted=True)
    assert np.all(r["p"] >= -50 - 1e-9) and np.all(r["p"] <= 50 + 1e-9)
    assert r["objectif"] == pytest.approx(r["best_f"], rel=1e-12, abs=1e-9)
