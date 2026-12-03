"""Agents de bandit contextuel et boucle de simulation (environnement SYNTHÉTIQUE).

- ``LinUCB`` : LinUCB « disjoint » (Li, Chu, Langford, Schapire 2010, algo. 1).
  Pour chaque action a : A_a = ridge * I + Σ x xᵀ, b_a = Σ r x,
  θ_a = A_a⁻¹ b_a, score = θ_aᵀ x + alpha * sqrt(xᵀ A_a⁻¹ x).
  A_a⁻¹ est tenu à jour par Sherman-Morrison :
  (A + x xᵀ)⁻¹ = A⁻¹ − (A⁻¹ x)(A⁻¹ x)ᵀ / (1 + xᵀ A⁻¹ x).
- ``EpsGreedyLinear`` : même modèle ridge, action gloutonne argmax θ_aᵀ x avec
  probabilité 1 − eps, action uniforme sinon.
- ``RandomAgent`` : action uniforme.
- ``OracleAgent`` : argmax de l'espérance VRAIE de la récompense (connaît
  l'environnement, jamais le bruit) ; c'est la référence du regret.

Égalités d'argmax départagées au hasard avec le générateur de l'agent.
Tout l'aléa passe par ``np.random.default_rng``.

SYNTHÉTIQUE : ces agents jouent dans un environnement simulé
(``loupgris.env``) qui ne dit rien de vrais loups.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from loupgris.env import N_ACTIONS, N_FEATURES, Contexts, HuntEnv, features


def _argmax_random_ties(v: np.ndarray, rng: np.random.Generator) -> int:
    m = v.max()
    idx = np.flatnonzero(v >= m)
    if idx.size == 1:
        return int(idx[0])
    return int(rng.choice(idx))


class _RidgeArms:
    """Régression ridge par action, A⁻¹ tenu à jour par Sherman-Morrison."""

    def __init__(self, n_actions: int = N_ACTIONS, d: int = N_FEATURES,
                 ridge: float = 1.0, seed: int | None = 0) -> None:
        if ridge <= 0:
            raise ValueError("ridge doit être > 0")
        self.n_actions = n_actions
        self.d = d
        self.ridge = float(ridge)
        self.seed = seed
        self.reset()

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.A_inv = np.tile(np.eye(self.d) / self.ridge, (self.n_actions, 1, 1))
        self.b = np.zeros((self.n_actions, self.d))
        self.theta = np.zeros((self.n_actions, self.d))
        self.counts = np.zeros(self.n_actions, dtype=int)

    def update(self, x: np.ndarray, a: int, r: float) -> None:
        x = np.asarray(x, dtype=float)
        Ainv = self.A_inv[a]
        Ax = Ainv @ x
        self.A_inv[a] = Ainv - np.outer(Ax, Ax) / (1.0 + x @ Ax)
        self.b[a] += r * x
        self.theta[a] = self.A_inv[a] @ self.b[a]
        self.counts[a] += 1

    def predict(self, x: np.ndarray) -> np.ndarray:
        """θ_aᵀ x pour chaque action."""
        return self.theta @ np.asarray(x, dtype=float)


class LinUCB(_RidgeArms):
    name = "LinUCB"

    def __init__(self, alpha: float = 1.0, **kw) -> None:
        if alpha < 0:
            raise ValueError("alpha doit être >= 0")
        self.alpha = float(alpha)
        super().__init__(**kw)

    def scores(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        Ax = self.A_inv @ x                      # (K, d)
        var = np.maximum(Ax @ x, 0.0)            # xᵀ A_a⁻¹ x, (K,)
        return self.theta @ x + self.alpha * np.sqrt(var)

    def select(self, x: np.ndarray, ctx=None) -> int:
        return _argmax_random_ties(self.scores(x), self.rng)


class EpsGreedyLinear(_RidgeArms):
    name = "epsilon-greedy"

    def __init__(self, eps: float = 0.1, **kw) -> None:
        if not 0.0 <= eps <= 1.0:
            raise ValueError("eps doit être dans [0, 1]")
        self.eps = float(eps)
        super().__init__(**kw)

    def select(self, x: np.ndarray, ctx=None) -> int:
        if self.rng.random() < self.eps:
            return int(self.rng.integers(self.n_actions))
        return _argmax_random_ties(self.predict(x), self.rng)


class RandomAgent:
    name = "aléatoire"

    def __init__(self, n_actions: int = N_ACTIONS, seed: int | None = 0, **kw) -> None:
        self.n_actions = n_actions
        self.seed = seed
        self.reset()

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def select(self, x: np.ndarray, ctx=None) -> int:
        return int(self.rng.integers(self.n_actions))

    def update(self, x, a, r) -> None:  # n'apprend rien
        pass


class OracleAgent:
    """Connaît l'espérance vraie μ(x, a) de l'environnement, PAS le bruit."""

    name = "oracle"

    def __init__(self, env: HuntEnv, seed: int | None = 0, **kw) -> None:
        self.env = env
        self.seed = seed
        self.reset()

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def select(self, x: np.ndarray, ctx: tuple[int, float, float]) -> int:
        state, energy, stress = ctx
        return _argmax_random_ties(self.env.mean_rewards(state, energy, stress), self.rng)

    def update(self, x, a, r) -> None:
        pass


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

@dataclass
class EpisodeData:
    """Données d'un épisode, communes à tous les agents à graine égale."""

    contexts: Contexts
    X: np.ndarray       # (T, d) variables des agents linéaires
    mu: np.ndarray      # (T, K) espérances vraies
    noise: np.ndarray   # (T, K) bruit (seul celui de l'action choisie est vu)


def make_episode(env: HuntEnv, T: int, seed: int) -> EpisodeData:
    rng = np.random.default_rng(seed)
    ctx = env.sample_contexts(rng, T)
    noise = env.sample_noise(rng, T)
    X = features(ctx.state, ctx.energy, ctx.stress)
    return EpisodeData(contexts=ctx, X=X, mu=env.mean_rewards_ctx(ctx), noise=noise)


def run_agent(agent, ep: EpisodeData) -> dict[str, np.ndarray]:
    """Joue ``agent`` sur l'épisode ; renvoie actions, regret instantané
    (pseudo-regret max_a μ − μ(a_t)) et récompense observée."""
    agent.reset()
    T = ep.X.shape[0]
    actions = np.empty(T, dtype=int)
    rewards = np.empty(T)
    for t in range(T):
        x = ep.X[t]
        a = agent.select(x, ep.contexts[t])
        r = ep.mu[t, a] + ep.noise[t, a]
        agent.update(x, a, r)
        actions[t] = a
        rewards[t] = r
    inst_regret = ep.mu.max(axis=1) - ep.mu[np.arange(T), actions]
    return {"actions": actions, "regret": inst_regret, "reward": rewards}


AGENT_CODES = {"LinUCB": 1, "epsilon-greedy": 2, "aléatoire": 3, "oracle": 4}


def agent_seed(seed: int, name: str) -> np.random.SeedSequence:
    """Générateur d'exploration propre à chaque agent, dérivé de la graine."""
    return np.random.SeedSequence([seed, AGENT_CODES[name]])


def make_agents(env: HuntEnv, seed: int, alpha: float, eps: float,
                ridge: float = 1.0) -> dict:
    return {
        "LinUCB": LinUCB(alpha=alpha, ridge=ridge, seed=agent_seed(seed, "LinUCB")),
        "epsilon-greedy": EpsGreedyLinear(eps=eps, ridge=ridge,
                                          seed=agent_seed(seed, "epsilon-greedy")),
        "aléatoire": RandomAgent(seed=agent_seed(seed, "aléatoire")),
        "oracle": OracleAgent(env, seed=agent_seed(seed, "oracle")),
    }


def best_linear_policy_regret(env: HuntEnv, n: int = 200_000, seed: int = 12345) -> float:
    """Regret moyen par tour de la politique gloutonne de la meilleure
    approximation linéaire (moindres carrés de μ sur les variables, sous la
    loi des contextes). Mesure du défaut de spécification du modèle linéaire."""
    rng = np.random.default_rng(seed)
    ctx = env.sample_contexts(rng, n)
    X = features(ctx.state, ctx.energy, ctx.stress)
    mu = env.mean_rewards_ctx(ctx)
    theta = np.linalg.lstsq(X, mu, rcond=None)[0]
    pol = (X @ theta).argmax(axis=1)
    return float(np.mean(mu.max(axis=1) - mu[np.arange(n), pol]))
