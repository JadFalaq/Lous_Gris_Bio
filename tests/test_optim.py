"""Tests de la phase 1 (optimisation), par le COMPORTEMENT (jamais isinstance)."""

from __future__ import annotations

import numpy as np
import pytest

from loupgris.baselines import pso_optimize, random_search
from loupgris.benchmarks import DOMAINS, FUNCTIONS, make_benchmark, shift_vector
from loupgris.gwo import gwo_optimize, multipack_optimize
from loupgris.stats import StatLedger, friedman, holm, rank_biserial_paired, wilcoxon_paired


def _mp_nomig(*args, **kw):
    return multipack_optimize(*args, migrate=False, **kw)


def _gwo10(*args, **kw):
    return gwo_optimize(*args, n_wolves=10, **kw)


OPTIMIZERS = {
    "gwo": gwo_optimize,
    "gwo10": _gwo10,
    "multipack": multipack_optimize,
    "multipack_nomig": _mp_nomig,
    "pso": pso_optimize,
    "pso_ring": lambda *a, **k: pso_optimize(*a, topology="ring", **k),
    "random": random_search,
}
# Budgets : < population, == population, non multiples de 30 et de 10, multiples.
BUDGETS = [1, 7, 29, 30, 31, 101, 457, 600]


@pytest.mark.parametrize("name", list(OPTIMIZERS))
@pytest.mark.parametrize("budget", BUDGETS)
def test_budget_history_and_best(name, budget):
    opt = OPTIMIZERS[name]
    f = make_benchmark("rastrigin", 5, shifted=True, seed=3)
    calls = []

    def counted(x):
        calls.append(np.array(x, copy=True))
        return f(x)

    res = opt(counted, 5, f.lb, f.ub, budget, seed=11)
    # Budget exact, compté de l'extérieur.
    assert len(calls) == budget
    assert res.n_evals == budget
    assert len(res.history) == budget
    # Historique décroissant au sens large et cohérent avec les appels.
    h = np.asarray(res.history)
    assert np.all(np.diff(h) <= 0)
    vals = np.array([f(x) for x in calls])
    assert np.array_equal(h, np.minimum.accumulate(vals))
    # Dernier élément == best_f == f(best_x), et best_x dans les bornes.
    assert h[-1] == res.best_f == f(res.best_x)
    assert np.all(res.best_x >= f.lb) and np.all(res.best_x <= f.ub)
    # Tous les points évalués sont dans la boîte.
    allx = np.array(calls)
    assert np.all(allx >= f.lb) and np.all(allx <= f.ub)


def test_vector_bounds_respected():
    lb = np.array([-1.0, 0.0, 2.0])
    ub = np.array([0.0, 5.0, 2.5])
    for name, opt in OPTIMIZERS.items():
        pts = []
        res = opt(lambda x: (pts.append(x.copy()), float(np.sum(x**2)))[1], 3, lb, ub, 333, seed=0)
        P = np.array(pts)
        assert np.all(P >= lb) and np.all(P <= ub), name
        assert res.n_evals == 333


@pytest.mark.parametrize("name", list(OPTIMIZERS))
def test_same_seed_same_result(name):
    opt = OPTIMIZERS[name]
    f = make_benchmark("ackley", 4, shifted=True, seed=5)
    r1 = opt(f, 4, f.lb, f.ub, 257, seed=42)
    r2 = opt(f, 4, f.lb, f.ub, 257, seed=42)
    r3 = opt(f, 4, f.lb, f.ub, 257, seed=43)
    assert np.array_equal(r1.history, r2.history)
    assert np.array_equal(r1.best_x, r2.best_x)
    assert not np.array_equal(r1.history, r3.history)


def test_does_not_consume_global_numpy_state():
    np.random.seed(0)
    before = np.random.random()
    np.random.seed(0)
    f = make_benchmark("sphere", 3)
    for opt in OPTIMIZERS.values():
        opt(f, 3, f.lb, f.ub, 50, seed=1)
    assert np.random.random() == before


def test_optimizers_actually_optimize():
    # Comportement minimal : sur sphere 5D, 3000 évaluations, chaque
    # métaheuristique fait beaucoup mieux que le premier point évalué et que
    # la recherche aléatoire.
    f = make_benchmark("sphere", 5, shifted=True, seed=0)
    rs = random_search(f, 5, f.lb, f.ub, 3000, seed=0).best_f
    for name in ("gwo", "multipack", "multipack_nomig", "pso"):
        r = OPTIMIZERS[name](f, 5, f.lb, f.ub, 3000, seed=0)
        assert r.best_f < 1e-3 * r.history[0], name
        assert r.best_f < rs, name


def test_unknown_kwargs_rejected():
    f = make_benchmark("sphere", 2)
    for opt in (gwo_optimize, multipack_optimize, pso_optimize, random_search):
        with pytest.raises(TypeError):
            opt(f, 2, f.lb, f.ub, 10, seed=0, nimportequoi=1)


def test_a_decreases_linearly_from_2_to_0():
    f = make_benchmark("sphere", 3)
    log = []
    gwo_optimize(f, 3, f.lb, f.ub, 30 * 11, seed=0, log=log)  # 10 itérations
    a = np.array([r["a"] for r in log])
    assert len(a) == 10
    assert a[0] == 2.0 and np.all(np.diff(a) < 0) and a[-1] > 0
    assert np.allclose(np.diff(a), -0.2)


class _FixedController:
    """Contrôleur jouet : a et taux constants, compte les appels."""

    def __init__(self, a, rate):
        self.a, self.rate, self.calls, self.resets = a, rate, [], 0

    def reset(self):
        self.resets += 1
        self.calls.clear()

    def step(self, energy, stress, distance):
        self.calls.append((energy, stress, distance))
        return self.a, self.rate


def test_controller_hook_inputs_in_range_and_used():
    f = make_benchmark("rastrigin", 4, shifted=True, seed=1)
    ctl = _FixedController(a=0.7, rate=0.3)
    log = []
    res = multipack_optimize(f, 4, f.lb, f.ub, 30 * 41 + 5, seed=0, controller=ctl, log=log,
                             migration_period=2)
    assert ctl.resets == 1
    assert res.n_evals == 30 * 41 + 5
    E, S, D = np.array(ctl.calls).T
    assert np.all((0 <= E) & (E <= 1)) and np.all(np.diff(E) < 0)
    assert np.all((0 <= S) & (S <= 1)) and np.all((0 <= D) & (D <= 1))
    assert D[0] == 1.0
    assert all(r["a"] == 0.7 and r["rate"] == 0.3 for r in log)
    # taux 0.3 sur des meutes de 10 -> 3 migrants par meute, 9 au total.
    assert {r["n_migrants"] for r in log if (r["iter"] + 1) % 2 == 0} == {9}
    assert {r["n_migrants"] for r in log if (r["iter"] + 1) % 2 == 1} == {0}


def test_controller_outputs_are_clipped():
    f = make_benchmark("sphere", 2)
    log = []
    gwo_optimize(f, 2, f.lb, f.ub, 200, seed=0, controller=_FixedController(5.0, -1.0), log=log)
    assert all(r["a"] == 2.0 for r in log)


def test_stress_counts_iterations_without_gain():
    # f constante : aucun gain après l'initialisation -> stress = min(1, k/10).
    log = []
    gwo_optimize(lambda x: 1.0, 2, -1, 1, 30 * 15, seed=0, log=log)
    s = [r["stress"] for r in log]
    assert s == [min(1.0, k / 10) for k in range(14)]


def test_migration_ablation_switch():
    f = make_benchmark("rastrigin", 4, shifted=True, seed=2)
    log_m, log_n = [], []
    multipack_optimize(f, 4, f.lb, f.ub, 3000, seed=0, log=log_m)
    multipack_optimize(f, 4, f.lb, f.ub, 3000, seed=0, migrate=False, log=log_n)
    assert sum(r["n_migrants"] for r in log_m) > 0
    assert sum(r["n_migrants"] for r in log_n) == 0


def test_multipack_single_pack_equals_gwo():
    f = make_benchmark("griewank", 3, shifted=True, seed=0)
    a = multipack_optimize(f, 3, f.lb, f.ub, 517, seed=9, n_packs=1, pack_size=30)
    b = gwo_optimize(f, 3, f.lb, f.ub, 517, seed=9)
    assert np.array_equal(a.history, b.history)


# ----------------------------------------------------------------- benchmarks
@pytest.mark.parametrize("name", FUNCTIONS)
@pytest.mark.parametrize("shifted", [False, True])
def test_known_optimum(name, shifted):
    for dim in (2, 10, 30):
        for seed in (0, 1, 29):
            f = make_benchmark(name, dim, shifted=shifted, seed=seed)
            assert f(f.x_star) == f.f_star == 0.0
            assert np.all(f.x_star > f.lb) and np.all(f.x_star < f.ub)
            # L'optimum est un minimum : des perturbations aléatoires font pire.
            rng = np.random.default_rng(seed)
            for _ in range(20):
                eps = rng.normal(size=dim) * 1e-3 * (f.ub - f.lb)
                assert f(f.x_star + eps) > f.f_star


def test_rosenbrock_unshifted_optimum_is_ones_not_origin():
    f = make_benchmark("rosenbrock", 10)
    assert np.array_equal(f.x_star, np.ones(10))
    assert f(np.zeros(10)) == 9.0


def test_shift_same_across_algorithms_different_across_seeds():
    # Le décalage ne dépend que de (fonction, dim, graine), pas de l'algorithme
    # ni de l'état du flux de l'algorithme.
    for name in FUNCTIONS:
        o_a = make_benchmark(name, 10, shifted=True, seed=4).x_star
        gwo_optimize(make_benchmark(name, 10, shifted=True, seed=4), 10, *DOMAINS[name], 100, seed=4)
        o_b = make_benchmark(name, 10, shifted=True, seed=4).x_star
        assert np.array_equal(o_a, o_b)
        assert np.array_equal(o_a, shift_vector(name, 10, 4))
        others = [shift_vector(name, 10, s) for s in range(30)]
        assert len({o.tobytes() for o in others}) == 30
        lb, ub = DOMAINS[name]
        assert all(np.all(o >= 0.8 * lb) and np.all(o <= 0.8 * ub) for o in others)


def test_shift_stream_distinct_from_algorithm_stream():
    o = shift_vector("sphere", 10, 7)
    lb, ub = DOMAINS["sphere"]
    alg = np.random.default_rng(7).uniform(0.8 * lb, 0.8 * ub, size=10)
    assert not np.allclose(o, alg)


def test_all_algorithms_see_same_problem_at_same_seed():
    # À graine égale, même fonction => mêmes valeurs en un point fixe.
    x = np.linspace(-1, 1, 10)
    vals = {make_benchmark("ackley", 10, shifted=True, seed=12)(x) for _ in OPTIMIZERS}
    assert len(vals) == 1


# ---------------------------------------------------------------------- stats
def test_holm_known_values():
    p = [0.01, 0.04, 0.03, 0.005]
    # triées : 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> max cumulé 0.06
    assert np.allclose(holm(p), [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(holm([0.5, 0.9]), [1.0, 1.0])
    out = holm([np.nan, 0.01])
    assert np.isnan(out[0]) and out[1] == 0.01


def test_wilcoxon_and_effect_size_on_toy_data():
    rng = np.random.default_rng(0)
    b = rng.normal(size=30)
    a = b - 1.0 - 0.1 * rng.random(30)        # a toujours meilleur (plus petit)
    w = wilcoxon_paired(a, b)
    assert w["p"] < 1e-5
    assert w["rank_biserial"] == -1.0 and w["frac_a_better"] == 1.0
    w2 = wilcoxon_paired(b, a)
    assert w2["rank_biserial"] == 1.0 and np.isclose(w2["p"], w["p"])
    same = wilcoxon_paired(b, b)
    assert same["p"] == 1.0 and same["rank_biserial"] == 0.0
    noise = wilcoxon_paired(rng.normal(size=30), rng.normal(size=30))
    assert noise["p"] > 0.01
    # rang-bisériale : d = [1, -2, 3] -> rangs [1, 2, 3] -> (1+3-2)/6
    assert np.isclose(rank_biserial_paired([1, 0, 3], [0, 2, 0]), 2 / 6)


def test_friedman_on_toy_data():
    rng = np.random.default_rng(1)
    base = rng.random((30, 1))
    M = np.hstack([base, base + 1, base + 2])
    fr = friedman(M)
    assert fr["p"] < 1e-10 and np.allclose(fr["mean_ranks"], [1, 2, 3])
    assert friedman(np.ones((10, 3)))["p"] == 1.0
    assert friedman(rng.random((30, 4)))["p"] > 0.01


def test_ledger_counts_and_global_holm():
    led = StatLedger()
    led.add("wilcoxon", "F1", "a-b", 0.01)
    led.add("wilcoxon", "F1", "a-c", 0.2)
    led.add("wilcoxon", "F2", "a-b", 0.02)
    led.add("wilcoxon", "F2", "a-c", 0.5)
    t = led.table()
    assert led.n_tests == 4
    assert np.allclose(t["p_holm_local"], [0.02, 0.2, 0.04, 0.5])
    assert np.allclose(t["p_holm_global"], [0.04, 0.4, 0.06, 0.5])
    assert list(t["perdu_par_correction_globale"]) == [False, False, True, False]


# =====================================================================
# Tests de DÉFINITION (Mirjalili 2014, CLAUDE.md) contre une transcription
# de référence indépendante, écrite ici avec des boucles scalaires.
# Convention de tirage aléatoire (documentée dans loupgris/gwo.py) :
#   init  X = rng.uniform(lb, ub, (N, dim)) ;
#   puis, à chaque itération, r1 = rng.random((N, 3, dim)) et
#   r2 = rng.random((N, 3, dim)) (indice 0, 1, 2 = alpha, beta, delta).
# Budget multiple de N : aucun sous-échantillonnage aléatoire.
# =====================================================================
from loupgris.gwo import _migrate_ring, is_gain  # noqa: E402


def _ref_gwo(f, dim, lb, ub, budget, seed, pack_sizes):
    """GWO de référence : renvoie (points évalués dans l'ordre, distances)."""
    rng = np.random.default_rng(seed)
    N = sum(pack_sizes)
    assert budget % N == 0
    pack = [p for p, s in enumerate(pack_sizes) for _ in range(s)]
    X = rng.uniform(lb, ub, size=(N, dim))
    archive = [[] for _ in pack_sizes]      # tous les (f, x) évalués, par meute
    evaluated = []

    def evaluate(X):
        for i in range(N):
            y = f(X[i])
            evaluated.append(X[i].copy())
            archive[pack[i]].append((y, X[i].copy()))

    def leaders(p):
        """alpha, beta, delta = 3 meilleures solutions DISTINCTES depuis le début."""
        out = []
        for y, x in sorted(archive[p], key=lambda t: t[0]):
            if not any(np.array_equal(x, z) for z in out):
                out.append(x)
            if len(out) == 3:
                break
        while len(out) < 3:
            out.append(out[-1])
        return out

    def mean_dist_to_own_alpha():
        return float(np.mean([np.linalg.norm(X[i] - leaders(pack[i])[0]) for i in range(N)]))

    evaluate(X)
    d0 = mean_dist_to_own_alpha()
    T = (budget - N) // N
    distances = []
    for t in range(T):
        a = 2.0 * (1.0 - t / T)               # a : 2 -> 0 linéairement
        r1 = rng.random((N, 3, dim))
        r2 = rng.random((N, 3, dim))
        Ls = [leaders(pack[i]) for i in range(N)]
        newX = np.empty_like(X)
        for i in range(N):
            for j in range(dim):
                xs = []
                for k in range(3):            # alpha, beta, delta
                    A = 2.0 * a * r1[i, k, j] - a
                    C = 2.0 * r2[i, k, j]
                    Dk = abs(C * Ls[i][k][j] - X[i, j])
                    xs.append(Ls[i][k][j] - A * Dk)
                newX[i, j] = min(max((xs[0] + xs[1] + xs[2]) / 3.0, lb), ub)
        X = newX
        evaluate(X)
        distances.append(min(1.0, max(0.0, mean_dist_to_own_alpha() / d0)))
    return np.array(evaluated), distances


class _Increasing:
    """f trompeuse : chaque évaluation est pire que toutes les précédentes.
    Avec des guides élitistes, alpha/beta/delta restent les 3 premiers loups."""

    def __init__(self):
        self.k = 0

    def __call__(self, x):
        self.k += 1
        return float(self.k)


_REF_CASES = {
    "gwo_7loups": (lambda f, b, s, log: gwo_optimize(f, 3, -5.0, 5.0, b, s, n_wolves=7, log=log), 3, 7 * 6, [7]),
    "mp_3x4_sansmig": (lambda f, b, s, log: multipack_optimize(f, 2, -5.0, 5.0, b, s, pack_size=4,
                                                              migrate=False, log=log), 2, 12 * 6, [4, 4, 4]),
}


@pytest.mark.parametrize("case", list(_REF_CASES))
@pytest.mark.parametrize("fkind", ["sphere_dec", "croissante"])
def test_gwo_matches_literal_reference(case, fkind):
    run, dim, budget, packs = _REF_CASES[case]

    def make_f():
        if fkind == "croissante":
            return _Increasing()
        o = np.linspace(-2.0, 3.0, dim)
        return lambda x: float(np.sum((np.asarray(x) - o) ** 2))

    ref_pts, ref_dist = _ref_gwo(make_f(), dim, -5.0, 5.0, budget, 17, packs)
    pts, log = [], []
    f = make_f()
    run(lambda x: (pts.append(np.array(x, copy=True)), f(x))[1], budget, 17, log)
    pts = np.array(pts)
    assert pts.shape == ref_pts.shape
    np.testing.assert_allclose(pts, ref_pts, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose([r["distance"] for r in log], ref_dist, rtol=1e-12, atol=1e-15)


def test_distance_definition_on_constructed_case():
    # Cas construit à la main : 2 meutes de 2 loups en dimension 1, f = |x|.
    # On vérifie la distance après 1 itération par le calcul direct de la
    # définition (moyenne des distances de chaque loup à l'alpha de SA meute,
    # divisée par la valeur à l'initialisation, bornée à [0, 1]).
    log, pts = [], []
    multipack_optimize(lambda x: (pts.append(x.copy()), float(abs(x[0])))[1], 1, -10.0, 10.0, 8, 3,
                       n_packs=2, pack_size=2, migrate=False, log=log)
    P = np.array(pts)[:, 0]
    x0, x1 = P[:4], P[4:]                 # initialisation, puis itération 1
    meute = [0, 0, 1, 1]

    def alpha(points_par_meute, p):       # meilleur point (f = |x|) vu par la meute p
        v = np.asarray(points_par_meute[p])
        return v[np.argmin(np.abs(v))]

    vus0 = {0: x0[:2], 1: x0[2:]}
    vus1 = {0: np.r_[x0[:2], x1[:2]], 1: np.r_[x0[2:], x1[2:]]}
    d0 = np.mean([abs(x0[i] - alpha(vus0, meute[i])) for i in range(4)])
    d1 = np.mean([abs(x1[i] - alpha(vus1, meute[i])) for i in range(4)])
    assert d0 > 0
    assert log[0]["distance_raw"] == pytest.approx(d1, rel=1e-12)
    assert log[0]["distance"] == pytest.approx(min(1.0, d1 / d0), rel=1e-12)


def test_gain_tolerance_definition():
    # Gain = amélioration > 1e-8 * max(1, |meilleur|) (CLAUDE.md).
    assert not is_gain(1.0, 1.0 - 5e-9)
    assert is_gain(1.0, 1.0 - 2e-8)
    assert not is_gain(1e4, 1e4 - 5e-5)          # seuil 1e-4
    assert is_gain(1e4, 1e4 - 2e-4)
    assert not is_gain(1e-3, 1e-3 - 5e-9)        # max(1, |m|) = 1
    # Comportement : f qui s'améliore à chaque appel de 1e-12 seulement :
    # jamais de gain au sens du contrat -> le stress monte de 0.1 par itération.
    c = {"k": 0}

    def tiny(x):
        c["k"] += 1
        return 1.0 - 1e-12 * c["k"]

    log = []
    gwo_optimize(tiny, 2, -1, 1, 30 * 13, seed=0, log=log)
    assert [r["stress"] for r in log] == [min(1.0, k / 10) for k in range(12)]


def test_migration_replaces_worst_with_best_of_previous_pack():
    # Cas construit à la main (dimension 1, 3 meutes de 3, taux 0.5 -> k = 2).
    X = np.array([[0.], [1.], [2.], [10.], [11.], [12.], [20.], [21.], [22.]])
    fit = np.array([5., 1., 3., 50., 40., 60., 9., 8., 7.])
    Lx = np.array([[[-1.], [1.], [2.]], [[11.], [10.], [12.]], [[22.], [21.], [20.]]])
    Lf = np.array([[0.5, 1., 3.], [40., 50., 60.], [7., 8., 9.]])
    starts = np.array([0, 3, 6, 9])
    n = _migrate_ring(X, fit, Lx, Lf, starts, 0.5)
    assert n == 6
    # meute 0 -> 1 : (-1 ; 0.5) et (1 ; 1) remplacent les pires de la meute 1 (f = 60 puis 50)
    # meute 1 -> 2 : (11 ; 40) et (10 ; 50) remplacent f = 9 puis 8
    # meute 2 -> 0 : (22 ; 7) et (21 ; 8) remplacent f = 5 puis 3
    assert X[:, 0].tolist() == [22., 1., 21., 1., 11., -1., 11., 10., 22.]
    assert fit.tolist() == [7., 1., 8., 1., 40., 0.5, 40., 50., 7.]
    assert Lf[1].tolist() == [0.5, 1., 40.] and Lx[1, :, 0].tolist() == [-1., 1., 11.]
    assert Lf[0].tolist() == [0.5, 1., 3.] and Lf[2].tolist() == [7., 8., 9.]


def test_wilcoxon_pratt_against_hand_formula():
    # 4 différences nulles + 16 non nulles de modules distincts (n = 20).
    d = np.array([0, 0, 0, 0, 1, -2, 3, 4, 5, -6, 7, 8, 9, 10, -11, 12, 13, 14, 15, 16], float)
    b = np.full(20, 100.0)
    a = b + d
    # Référence (Pratt 1959, approximation normale ajustée de Cureton 1967,
    # sans correction de continuité) : les zéros sont classés (rangs 1..4)
    # mais ne comptent ni dans R+ ni dans R-.
    from scipy.stats import norm, rankdata
    n, nz = 20, 4
    r = rankdata(np.abs(d))
    r_plus = r[d > 0].sum()
    mean = (n * (n + 1) - nz * (nz + 1)) / 4
    var = (n * (n + 1) * (2 * n + 1) - nz * (nz + 1) * (2 * nz + 1)) / 24
    p_ref = 2 * norm.sf(abs(r_plus - mean) / np.sqrt(var))
    w = wilcoxon_paired(a, b)
    assert w["p"] == pytest.approx(p_ref, rel=1e-10)
    # La méthode « wilcox » (zéros jetés, n = 16, loi exacte) donne autre chose :
    # l'exemple discrimine bien les deux méthodes.
    from scipy.stats import wilcoxon
    p_wilcox = wilcoxon(a, b, zero_method="wilcox").pvalue
    assert abs(p_wilcox - p_ref) > 1e-3
