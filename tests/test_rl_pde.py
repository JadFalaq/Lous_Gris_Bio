"""Tests du module RL (bandit contextuel SYNTHÉTIQUE) et de l'EDP du marquage.

Les tests vérifient les DÉFINITIONS (formules, solutions exactes, invariants),
par le comportement, jamais par isinstance.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from loupgris import env as E
from loupgris import pde as P
from loupgris.bandit import (
    EpsGreedyLinear,
    LinUCB,
    OracleAgent,
    RandomAgent,
    make_agents,
    make_episode,
    run_agent,
)
from loupgris.common import ACTIONS, STATES

# ===========================================================================
# Environnement SYNTHÉTIQUE
# ===========================================================================


def _reference_mean_reward(nu, s, e, z, a):
    """Réécriture indépendante, scalaire, de la définition de la récompense."""
    gain = E.GAIN_TABLE[s, a] + E.GAIN_INTERCEPT[a] + E.GAIN_ENERGY[a] * e
    if ACTIONS[a] == "attaquer":
        sig = 1.0 / (1.0 + math.exp(-(e - E.E_SEUIL) / E.E_LARGEUR))
        gain *= (1.0 - nu) + nu * sig
    cost = E.COST_BASE[a] + E.COST_FATIGUE[a] * (1.0 - e)
    risk = E.RISK_BASE[a] + E.RISK_STRESS[a] * z + nu * E.RISK_NL[a] * z * z * (1.0 - e)
    return E.W_GAIN * gain - E.W_COST * cost - E.W_RISK * risk


def _context_grid():
    for s in range(len(STATES)):
        for e in (0.0, 0.15, 0.39, 0.41, 0.7, 1.0):
            for z in (0.0, 0.33, 0.8, 1.0):
                yield s, e, z


def test_env_uses_shared_contracts():
    assert E.N_STATES == len(STATES) == 4
    assert E.N_ACTIONS == len(ACTIONS) == 5
    assert E.GAIN_TABLE.shape == (4, 5)
    x = E.features(2, 0.3, 0.7)
    np.testing.assert_allclose(x, [0, 0, 1, 0, 0.3, 0.7])


@pytest.mark.parametrize("nu", [0.0, 0.5, 1.0])
def test_env_mean_reward_matches_definition(nu):
    env = E.HuntEnv(nu=nu)
    for s, e, z in _context_grid():
        got = env.mean_rewards(s, e, z)
        ref = [_reference_mean_reward(nu, s, e, z, a) for a in range(5)]
        np.testing.assert_allclose(got, ref, atol=1e-12)


def test_env_hand_computed_value():
    # état attaque, énergie 0,3, stress 0,5, nu = 1, action attaquer :
    # gain = (0,90 + 0,35*0,3) * sigmoide(-2) ; coût = 0,35 + 0,40*0,7 ;
    # risque = 0,12 + 0,15*0,5 + 0,70*0,25*0,7.
    sig = 1.0 / (1.0 + math.exp(2.0))
    expected = 1.005 * sig - 0.5 * 0.63 - (0.12 + 0.075 + 0.1225)
    got = E.HuntEnv(nu=1.0).mean_rewards(3, 0.3, 0.5)[ACTIONS.index("attaquer")]
    assert got == pytest.approx(expected, abs=1e-12)
    # se_reposer : gain 0,45*(1-e), coût 0,5*0,02, risque nul.
    got_rest = E.HuntEnv(nu=1.0).mean_rewards(0, 0.2, 0.9)[ACTIONS.index("se_reposer")]
    assert got_rest == pytest.approx(0.45 * 0.8 - 0.01, abs=1e-12)


def test_env_linear_iff_nu_zero():
    rng = np.random.default_rng(0)
    for nu, linear in [(0.0, True), (1.0, False)]:
        env = E.HuntEnv(nu=nu)
        ctx = env.sample_contexts(rng, 5000)
        X = E.features(ctx.state, ctx.energy, ctx.stress)
        mu = env.mean_rewards_ctx(ctx)
        theta = np.linalg.lstsq(X, mu, rcond=None)[0]
        resid = np.abs(X @ theta - mu).max()
        if linear:
            assert resid < 1e-10
        else:
            assert resid > 1e-2


def test_env_sampled_rewards_have_declared_mean_and_sd():
    env = E.HuntEnv(nu=1.0)
    rng = np.random.default_rng(1)
    n = 20000
    for s, e, z in [(3, 0.3, 0.5), (1, 0.8, 0.1)]:
        mu = env.mean_rewards(s, e, z)
        for a in range(5):
            r = np.array([env.sample_reward(rng, s, e, z, a) for _ in range(n)])
            assert abs(r.mean() - mu[a]) < 5 * E.NOISE_SD / math.sqrt(n)
            assert abs(r.std() - E.NOISE_SD) < 0.02
    noise = env.sample_noise(rng, 50000)
    assert noise.shape == (50000, 5)
    assert abs(noise.mean()) < 0.01 and abs(noise.std() - E.NOISE_SD) < 0.01


def test_env_context_distribution():
    env = E.HuntEnv()
    ctx = env.sample_contexts(np.random.default_rng(2), 100000)
    freq = np.bincount(ctx.state, minlength=4) / len(ctx)
    np.testing.assert_allclose(freq, E.STATE_PROBS, atol=0.01)
    assert 0 <= ctx.energy.min() and ctx.energy.max() <= 1
    assert 0 <= ctx.stress.min() and ctx.stress.max() <= 1


# ===========================================================================
# LinUCB / epsilon-greedy / aléatoire / oracle
# ===========================================================================


def _random_updates(agent, rng, n=60):
    xs, acts, rs = [], [], []
    for _ in range(n):
        x = rng.normal(size=agent.d)
        a = int(rng.integers(agent.n_actions))
        r = float(rng.normal())
        agent.update(x, a, r)
        xs.append(x), acts.append(a), rs.append(r)
    return np.array(xs), np.array(acts), np.array(rs)


@pytest.mark.parametrize("ridge", [1.0, 0.3])
def test_linucb_update_matches_direct_solve(ridge):
    rng = np.random.default_rng(3)
    ag = LinUCB(alpha=0.7, ridge=ridge, seed=0)
    X, A, R = _random_updates(ag, rng)
    for a in range(ag.n_actions):
        Xa, Ra = X[A == a], R[A == a]
        Amat = ridge * np.eye(ag.d) + Xa.T @ Xa
        bvec = Xa.T @ Ra
        np.testing.assert_allclose(ag.A_inv[a], np.linalg.inv(Amat), atol=1e-10)
        np.testing.assert_allclose(ag.theta[a], np.linalg.solve(Amat, bvec), atol=1e-10)
        np.testing.assert_allclose(ag.b[a], bvec, atol=1e-12)
    # Scores UCB : θᵀx + α sqrt(xᵀ A⁻¹ x), calculés par résolution directe.
    for _ in range(10):
        x = rng.normal(size=ag.d)
        ref = []
        for a in range(ag.n_actions):
            Xa, Ra = X[A == a], R[A == a]
            Amat = ridge * np.eye(ag.d) + Xa.T @ Xa
            th = np.linalg.solve(Amat, Xa.T @ Ra)
            ref.append(th @ x + 0.7 * math.sqrt(x @ np.linalg.solve(Amat, x)))
        np.testing.assert_allclose(ag.scores(x), ref, atol=1e-10)


def test_linucb_bonus_is_square_root_of_variance():
    # Sans données (A = I) : θ = 0 et score = α ‖x‖ pour chaque action.
    ag = LinUCB(alpha=2.0, ridge=1.0, seed=0)
    x = np.array([3.0, 0.0, 0.0, 0.0, 4.0, 0.0])  # ‖x‖ = 5
    np.testing.assert_allclose(ag.scores(x), 2.0 * 5.0)
    # Homogénéité : bonus(2x) = 2 bonus(x) (et non 4 sans racine).
    np.testing.assert_allclose(ag.scores(2 * x), 2 * ag.scores(x))


def test_linucb_select_is_argmax_and_update_only_chosen_arm():
    rng = np.random.default_rng(4)
    ag = LinUCB(alpha=0.5, seed=0)
    _random_updates(ag, rng, 30)
    for _ in range(20):
        x = rng.normal(size=ag.d)
        assert ag.select(x) == int(np.argmax(ag.scores(x)))
    before = ag.A_inv.copy(), ag.b.copy()
    ag.update(np.ones(ag.d), 2, 1.0)
    for a in (0, 1, 3, 4):
        np.testing.assert_array_equal(ag.A_inv[a], before[0][a])
        np.testing.assert_array_equal(ag.b[a], before[1][a])
    assert not np.allclose(ag.A_inv[2], before[0][2])


def test_linucb_alpha_zero_is_greedy_and_reset_clears():
    rng = np.random.default_rng(5)
    ag = LinUCB(alpha=0.0, seed=0)
    eg = EpsGreedyLinear(eps=0.0, seed=0)
    for _ in range(40):
        x, a, r = rng.normal(size=6), int(rng.integers(5)), float(rng.normal())
        ag.update(x, a, r)
        eg.update(x, a, r)
    for _ in range(20):
        x = rng.normal(size=6)
        assert ag.select(x) == eg.select(x) == int(np.argmax(eg.predict(x)))
    ag.reset()
    np.testing.assert_array_equal(ag.A_inv, np.tile(np.eye(6), (5, 1, 1)))
    np.testing.assert_array_equal(ag.b, 0)


def test_eps_greedy_exploration_rate_and_random_uniformity():
    rng = np.random.default_rng(6)
    eg = EpsGreedyLinear(eps=0.2, seed=1)
    eg.update(np.ones(6), 0, 10.0)  # action 0 nettement meilleure
    x = np.ones(6)
    n = 20000
    picks = np.array([eg.select(x) for _ in range(n)])
    # P(action 0) = 1 - eps + eps/5 = 0,84 ; autres : eps/5 = 0,04.
    freq = np.bincount(picks, minlength=5) / n
    np.testing.assert_allclose(freq, [0.84, 0.04, 0.04, 0.04, 0.04], atol=0.01)
    ra = RandomAgent(seed=2)
    freq = np.bincount([ra.select(x) for _ in range(n)], minlength=5) / n
    np.testing.assert_allclose(freq, 0.2, atol=0.01)
    del rng


def test_oracle_is_argmax_of_true_mean_and_ignores_noise():
    env = E.HuntEnv(nu=1.0)
    orc = OracleAgent(env, seed=0)
    for s, e, z in _context_grid():
        ref = [_reference_mean_reward(1.0, s, e, z, a) for a in range(5)]
        assert orc.select(E.features(s, e, z), (s, e, z)) == int(np.argmax(ref))
    # Même contextes, bruits différents : mêmes actions, regret nul.
    ep1 = make_episode(env, 400, seed=211)
    ep2 = make_episode(env, 400, seed=211)
    ep2.noise = np.random.default_rng(99).normal(0, 5.0, size=ep2.noise.shape)
    o1, o2 = run_agent(orc, ep1), run_agent(orc, ep2)
    np.testing.assert_array_equal(o1["actions"], o2["actions"])
    assert o1["regret"].sum() == 0.0 and o2["regret"].sum() == 0.0


def test_oracle_beats_every_fixed_action_on_sampled_rewards():
    # Contrôle par Monte-Carlo sur les récompenses TIRÉES (pas sur μ).
    env = E.HuntEnv(nu=1.0)
    ep = make_episode(env, 20000, seed=212)
    orc = run_agent(OracleAgent(env, seed=0), ep)
    real = ep.mu + ep.noise
    for a in range(5):
        assert orc["reward"].mean() > real[:, a].mean() + 0.05


def test_episode_paired_and_regret_nonnegative():
    env = E.HuntEnv(nu=1.0)
    ep = make_episode(env, 300, seed=207)
    ep_b = make_episode(env, 300, seed=207)
    np.testing.assert_array_equal(ep.X, ep_b.X)
    np.testing.assert_array_equal(ep.noise, ep_b.noise)
    for name, ag in make_agents(env, 207, alpha=0.5, eps=0.1).items():
        out = run_agent(ag, ep)
        assert out["regret"].shape == (300,)
        assert np.all(out["regret"] >= 0)
        np.testing.assert_allclose(
            out["reward"], ep.mu[np.arange(300), out["actions"]] + ep.noise[np.arange(300), out["actions"]]
        )
        out2 = run_agent(ag, ep)  # reset() : reproductible
        np.testing.assert_array_equal(out["actions"], out2["actions"])


def test_linucb_learns_on_linear_env():
    # nu = 0 (modèle bien spécifié) : regret bien plus petit que l'aléatoire,
    # et regret de la 2e moitié < regret de la 1re moitié.
    env = E.HuntEnv(nu=0.0)
    for seed in (100, 101, 102):
        ep = make_episode(env, 2000, seed)
        ag = make_agents(env, seed, alpha=0.5, eps=0.1)
        lin = run_agent(ag["LinUCB"], ep)["regret"]
        rnd = run_agent(ag["aléatoire"], ep)["regret"]
        assert lin.sum() < rnd.sum() / 4
        assert lin[1000:].sum() < lin[:1000].sum()


# ---------------------------------------------------------------------------
# Câblage de la simulation et du script d'expérience (graines hors campagne)
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def run_rl():
    spec = importlib.util.spec_from_file_location("run_rl_sous_test", ROOT / "experiments" / "run_rl.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _SpyAgent:
    """Agent espion : actions uniformes, enregistre ce que run_agent lui donne."""

    name = "espion"

    def __init__(self):
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(0)
        self.log = []

    def select(self, x, ctx=None):
        return int(self.rng.integers(5))

    def update(self, x, a, r):
        self.log.append((np.array(x, copy=True), a, r))


def test_agents_learn_from_noisy_observed_reward():
    # L'agent doit être mis à jour avec r = μ + bruit de l'épisode, pas avec μ.
    env = E.HuntEnv(nu=1.0)
    ep = make_episode(env, 200, seed=213)
    spy = _SpyAgent()
    out = run_agent(spy, ep)
    assert len(spy.log) == 200
    for t, (x, a, r) in enumerate(spy.log):
        assert a == out["actions"][t]
        np.testing.assert_array_equal(x, ep.X[t])
        assert r == ep.mu[t, a] + ep.noise[t, a]
    rs = np.array([r for _, _, r in spy.log])
    assert np.abs(rs - ep.mu[np.arange(200), out["actions"]]).max() > 0.1


@pytest.mark.parametrize("nu", [1.0, 0.5])
def test_make_agents_oracle_uses_episode_environment(nu):
    env = E.HuntEnv(nu=nu)
    ep = make_episode(env, 3000, seed=214)
    oracle = make_agents(env, 214, alpha=1.0, eps=0.05)["oracle"]
    assert run_agent(oracle, ep)["regret"].sum() == 0.0


def test_noise_independent_across_actions():
    for noise in (E.HuntEnv().sample_noise(np.random.default_rng(215), 20000),
                  make_episode(E.HuntEnv(), 20000, 215).noise):
        corr = np.corrcoef(noise.T)
        assert np.abs(corr[~np.eye(5, dtype=bool)]).max() < 0.05  # ~7 écarts-types
        for a in range(5):
            for b in range(a + 1, 5):
                assert not np.allclose(noise[:, a], noise[:, b])


def test_agents_have_distinct_exploration_streams():
    ags = make_agents(E.HuntEnv(), 217, alpha=1.0, eps=0.05)
    draws = {n: tuple(np.random.default_rng(a.seed).integers(0, 2**31, 4)) for n, a in ags.items()}
    assert len(set(draws.values())) == len(draws)


def test_campaign_job_shares_one_episode_across_agents(run_rl, monkeypatch):
    seen = []
    real = run_rl.run_agent

    def spy(agent, ep):
        seen.append((agent.name, ep))
        return real(agent, ep)

    monkeypatch.setattr(run_rl, "run_agent", spy)
    nu, seed, out = run_rl._campaign_job((1.0, 216, 60, 1.0, 0.05))
    assert sorted(n for n, _ in seen) == sorted(run_rl.AGENTS) == sorted(out)
    ref = make_episode(E.HuntEnv(nu=1.0), 60, 216)
    for _, ep in seen:
        np.testing.assert_array_equal(ep.X, ref.X)
        np.testing.assert_array_equal(ep.mu, ref.mu)
        np.testing.assert_array_equal(ep.noise, ref.noise)


@pytest.mark.parametrize("quick", [False, True])
def test_tuning_seeds_disjoint_from_campaign(run_rl, quick):
    cfg = run_rl.make_config(quick)
    assert cfg["seeds"] == list(range(5 if quick else 30))
    assert set(cfg["tune_seeds"]).isdisjoint(cfg["seeds"])
    assert min(cfg["tune_seeds"]) >= 1000

    class FakePool:  # aucun agent lancé : on vérifie seulement les tâches demandées
        def __init__(self):
            self.jobs = []

        def map(self, fn, jobs, chunksize=1):
            jobs = list(jobs)
            self.jobs += jobs
            return [(kind, param, seed, float(param)) for kind, param, seed, _ in jobs]

    pool = FakePool()
    _, alpha, eps = run_rl.tune(cfg["tune_seeds"], cfg["T"], pool)
    assert {job[2] for job in pool.jobs} == set(cfg["tune_seeds"])
    assert alpha == min(run_rl.ALPHAS) and eps == min(run_rl.EPSS)


# ===========================================================================
# EDP : ∂c/∂t = D Δc − λ c + s, Neumann, Euler explicite
# ===========================================================================


def test_dt_limit_formula_and_enforcement():
    D, h, lam = 0.7, 0.05, 3.0
    assert P.dt_limit(D, h, lam) == pytest.approx(1.0 / (4 * D / h**2 + lam), rel=1e-15)
    c0 = np.ones((20, 20))
    with pytest.raises(ValueError):
        P.solve(c0, D, lam, 0.0, h, 1.01 * P.dt_limit(D, h, lam), 1)
    P.solve(c0, D, lam, 0.0, h, P.dt_limit(D, h, lam), 1)  # à la limite : accepté


def test_laplacian_neumann_on_quadratic_and_constant():
    N, L = 16, 1.0
    X, Y, h = P.grid(N, L)
    np.testing.assert_allclose(P.laplacian_neumann(np.full((N, N), 3.2), h), 0, atol=1e-10)
    # Intérieur : Δ(x² + 3y²) = 8 exactement pour le schéma à 5 points.
    lap = P.laplacian_neumann(X**2 + 3 * Y**2, h)
    np.testing.assert_allclose(lap[1:-1, 1:-1], 8.0, atol=1e-8)


@pytest.mark.parametrize("k,m", [(1, 2), (0, 3), (2, 0), (3, 3)])
def test_cosine_mode_matches_fully_discrete_exact(k, m):
    # Le schéma complet doit reproduire (1 + Δt μ_h)^n × mode à l'arrondi près :
    # vérifie à la fois le stencil (facteur 4), le bord de Neumann et λ.
    N, D, lam = 24, 0.8, 4.0
    X, Y, h = P.grid(N)
    dt = 0.9 * P.dt_limit(D, h, lam)
    n = 150
    c = P.solve(P.cosine_mode(X, Y, k, m), D, lam, 0.0, h, dt, n)
    ref = P.fully_discrete_cosine(X, Y, n, dt, D, lam, h, k, m)
    np.testing.assert_allclose(c, ref, atol=1e-12)


@pytest.mark.parametrize("k,m", [(1, 2), (0, 1), (2, 2)])
def test_cosine_analytic_solution_recovered(k, m):
    N, D, lam = 48, 1.0, 5.0
    X, Y, h = P.grid(N)
    dt = 0.5 * P.dt_limit(D, h, lam)
    n = 400
    t = n * dt
    c = P.solve(P.cosine_mode(X, Y, k, m), D, lam, 0.0, h, dt, n)
    exact = P.analytic_cosine(X, Y, t, D, lam, k, m)
    amp = math.exp(-(D * (k * k + m * m) * math.pi**2 + lam) * t)
    assert np.abs(c - exact).max() < 2e-3 * amp
    # λ compte : l'erreur relative serait ~ λ t sans lui.
    assert lam * t > 0.02


def _slope(hs, errs):
    return float(np.polyfit(np.log(hs), np.log(errs), 1)[0])


def test_spatial_convergence_order_two():
    D, lam, k, m, T = 1.0, 1.0, 1, 2, 0.02
    Ns = [8, 16, 32]
    dt = T / math.ceil(T / (0.1 * P.dt_limit(D, 1.0 / max(Ns), lam)))
    errs = []
    for N in Ns:
        X, Y, h = P.grid(N)
        n = round(T / dt)
        c = P.solve(P.cosine_mode(X, Y, k, m), D, lam, 0.0, h, dt, n)
        errs.append(np.abs(c - P.analytic_cosine(X, Y, n * dt, D, lam, k, m)).max())
    p = _slope([1.0 / N for N in Ns], errs)
    assert 1.85 < p < 2.15, (p, errs)


def test_time_convergence_order_one():
    # Grille fixe ; référence = solution exacte du problème semi-discret, donc
    # l'erreur est purement temporelle.
    D, lam, k, m, N = 1.0, 2.0, 2, 3, 16
    X, Y, h = P.grid(N)
    lim = P.dt_limit(D, h, lam)
    T = 32 * lim
    dts, errs = [], []
    for j in range(5):
        dt = lim / 2**j
        n = 32 * 2**j
        c = P.solve(P.cosine_mode(X, Y, k, m), D, lam, 0.0, h, dt, n)
        errs.append(np.abs(c - P.semidiscrete_cosine(X, Y, T, D, lam, h, k, m)).max())
        dts.append(dt)
    p = _slope(dts, errs)
    assert 0.9 < p < 1.1, (p, errs)


def test_positivity_at_the_limit():
    rng = np.random.default_rng(8)
    N, D, lam = 32, 0.5, 2.0
    _, _, h = P.grid(N)
    dt = P.dt_limit(D, h, lam)
    c0 = np.zeros((N, N))
    c0[N // 2, N // 2] = 1.0 / h**2  # dépôt ponctuel : le cas le plus défavorable
    c0[3, 20] = 7.0
    s = np.where(rng.random((N, N)) < 0.05, rng.random((N, N)), 0.0)
    c, hist = P.solve(c0, D, lam, s, h, dt, 300, monitor=True)
    # À la limite exacte, le coefficient central vaut 0 : tolérance d'arrondi seulement.
    assert hist["min"].min() >= -1e-12 * np.abs(c0).max()
    _, hist95 = P.solve(c0, D, lam, s, h, 0.95 * dt, 300, monitor=True)
    assert hist95["min"].min() >= 0.0
    # Juste au-delà de la limite, le dépôt ponctuel devient négatif dès le 1er pas.
    c1 = P.solve(c0, D, lam, 0.0, h, 1.05 * dt, 1, allow_unstable=True)
    assert c1.min() < 0


def test_mass_conservation_without_decay_and_source():
    rng = np.random.default_rng(9)
    N, D = 40, 0.3
    _, _, h = P.grid(N, L=2.0)
    c0 = rng.random((N, N))
    c0[0, :] += 5.0  # masse concentrée sur un bord
    _, hist = P.solve(c0, D, 0.0, 0.0, h, P.dt_limit(D, h), 500, monitor=True)
    m0 = hist["mass"][0]
    assert np.abs(hist["mass"] - m0).max() / m0 < 1e-12


def test_mass_balance_with_decay_and_source():
    # Σ Δc = 0 avec Neumann, donc M_{n+1} = (1 − λΔt) M_n + Δt h² Σ s exactement.
    rng = np.random.default_rng(10)
    N, D, lam = 30, 0.4, 1.5
    _, _, h = P.grid(N)
    dt = 0.8 * P.dt_limit(D, h, lam)
    s = rng.random((N, N))
    _, hist = P.solve(rng.random((N, N)), D, lam, s, h, dt, 200, monitor=True)
    M = hist["mass"]
    pred = (1 - lam * dt) * M[:-1] + dt * h**2 * s.sum()
    np.testing.assert_allclose(M[1:], pred, rtol=1e-12)


def test_steady_state_uniform_source():
    N, D, lam, s0 = 16, 1.0, 2.0, 3.0
    _, _, h = P.grid(N)
    c = P.solve(np.full((N, N), s0 / lam), D, lam, s0, h, P.dt_limit(D, h, lam), 50)
    np.testing.assert_allclose(c, s0 / lam, rtol=1e-13)


def test_instability_beyond_limit():
    N, D, lam = 32, 1.0, 0.1
    _, _, h = P.grid(N)
    lim = P.dt_limit(D, h, lam)
    assert P.stability_limit_exact(D, h, lam, N) < 1.05 * lim
    c0 = np.zeros((N, N))
    c0[N // 2, N // 2] = 1.0
    _, ok = P.solve(c0, D, lam, 0.0, h, 0.95 * lim, 400, monitor=True)
    _, bad = P.solve(c0, D, lam, 0.0, h, 1.05 * lim, 400, monitor=True,
                     allow_unstable=True)
    assert ok["maxabs"].max() <= 1.0 + 1e-12 and ok["min"].min() >= 0
    assert bad["maxabs"][-1] > 1e6
    assert bad["min"].min() < 0
