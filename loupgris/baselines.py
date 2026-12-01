"""Algorithmes de référence : PSO à constriction et recherche aléatoire.

Même contrat que le GWO : ``(f, dim, lb, ub, budget, seed, **kw) -> OptResult``,
minimisation, budget d'évaluations respecté exactement, aléa uniquement via
``np.random.default_rng(seed)``.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from loupgris.common import OptResult
from loupgris.gwo import BudgetTracker, _eval_subset, as_bounds

# Clerc & Kennedy (2002), « The particle swarm - explosion, stability, and
# convergence in a multidimensional complex space », IEEE TEC 6(1) :
# phi = c1 + c2 = 4.1, chi = 2 / |2 - phi - sqrt(phi^2 - 4 phi)| ~ 0.72984.
PSO_C1 = 2.05
PSO_C2 = 2.05
_PHI = PSO_C1 + PSO_C2
PSO_CHI = 2.0 / abs(2.0 - _PHI - np.sqrt(_PHI * _PHI - 4.0 * _PHI))


def pso_optimize(
    f: Callable[[np.ndarray], float],
    dim: int,
    lb: float | np.ndarray,
    ub: float | np.ndarray,
    budget: int,
    seed: int,
    n_particles: int = 30,
    chi: float = PSO_CHI,
    c1: float = PSO_C1,
    c2: float = PSO_C2,
    topology: str = "global",
    log: list | None = None,
    **kw: Any,
) -> OptResult:
    """PSO à coefficient de constriction (Clerc & Kennedy 2002).

    v <- chi * (v + c1 r1 (p - x) + c2 r2 (g - x)),   x <- x + v.

    Choix (littérature, non réglés) :
    - chi = 0.72984, c1 = c2 = 2.05 (Clerc & Kennedy 2002) ;
    - 30 particules (même taille que la meute du GWO de Mirjalili 2014 ;
      Bratton & Kennedy 2007 proposent 50) ;
    - topologie ``"global"`` (gbest) par défaut, ``"ring"`` (lbest, voisins
      i-1, i, i+1) disponible (Bratton & Kennedy 2007) ;
    - vitesse bornée à |v| <= ub - lb (Vmax = Xmax, Eberhart & Shi 2000) ;
    - vitesse initiale (U(lb, ub) - x) / 2 (SPSO 2007) ;
    - bord absorbant : position écrêtée, composante de vitesse mise à 0.
    ``log`` : liste optionnelle, un dict par itération (distance moyenne au
    meilleur global, brute et normalisée par sa valeur initiale).
    """
    if kw:
        raise TypeError(f"arguments inconnus pour pso_optimize : {sorted(kw)}")
    if topology not in ("global", "ring"):
        raise ValueError("topology doit être 'global' ou 'ring'")
    lo, hi = as_bounds(lb, ub, dim)
    rng = np.random.default_rng(seed)
    tracker = BudgetTracker(f, budget)
    n = int(n_particles)
    vmax = hi - lo

    X = rng.uniform(lo, hi, size=(n, dim))
    V = (rng.uniform(lo, hi, size=(n, dim)) - X) / 2.0
    fx = _eval_subset(tracker, X, rng)
    P = X.copy()
    Pf = fx.copy()
    if tracker.done:
        return tracker.result()

    def guides() -> np.ndarray:
        if topology == "global":
            return np.broadcast_to(P[np.argmin(Pf)], P.shape)
        idx = np.stack([np.roll(np.arange(n), 1), np.arange(n), np.roll(np.arange(n), -1)])
        best = idx[np.argmin(Pf[idx], axis=0), np.arange(n)]
        return P[best]

    g0 = P[np.argmin(Pf)]
    d0 = float(np.mean(np.linalg.norm(X - g0, axis=1)))
    t = 0
    while not tracker.done:
        G = guides()
        r1 = rng.random((n, dim))
        r2 = rng.random((n, dim))
        V = chi * (V + c1 * r1 * (P - X) + c2 * r2 * (G - X))
        V = np.clip(V, -vmax, vmax)
        X = X + V
        out = (X < lo) | (X > hi)
        X = np.clip(X, lo, hi)
        V[out] = 0.0
        fx = _eval_subset(tracker, X, rng)
        better = fx < Pf
        P[better] = X[better]
        Pf[better] = fx[better]
        if log is not None:
            d_raw = float(np.mean(np.linalg.norm(X - P[np.argmin(Pf)], axis=1)))
            log.append({"iter": t, "n_evals": tracker.n_evals, "distance_raw": d_raw,
                        "distance": float(np.clip(d_raw / d0, 0, 1)) if d0 > 0 else 0.0,
                        "best_f": tracker.best_f})
        t += 1
    return tracker.result()


def random_search(
    f: Callable[[np.ndarray], float],
    dim: int,
    lb: float | np.ndarray,
    ub: float | np.ndarray,
    budget: int,
    seed: int,
    chunk: int = 4096,
    **kw: Any,
) -> OptResult:
    """Recherche aléatoire uniforme dans [lb, ub]^dim (budget points tirés)."""
    if kw:
        raise TypeError(f"arguments inconnus pour random_search : {sorted(kw)}")
    lo, hi = as_bounds(lb, ub, dim)
    rng = np.random.default_rng(seed)
    tracker = BudgetTracker(f, budget)
    while not tracker.done:
        X = rng.uniform(lo, hi, size=(min(chunk, tracker.remaining), dim))
        for x in X:
            tracker(x)
    return tracker.result()
