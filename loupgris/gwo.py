"""Grey Wolf Optimizer (Mirjalili et al. 2014) et variante multi-meutes.

Référence : S. Mirjalili, S. M. Mirjalili, A. Lewis, « Grey Wolf Optimizer »,
Advances in Engineering Software 69 (2014) 46-61.

Rappel biologique : la hiérarchie alpha / beta / delta est une abstraction
algorithmique ; une meute sauvage est une famille (Mech 1999).

Équations (Mirjalili 2014, éq. 3.1-3.7), pour chaque loup X et chaque
guide L parmi (alpha, beta, delta) :
    A = 2 a r1 - a,   C = 2 r2,   r1, r2 ~ U(0, 1)^dim
    D = |C * L - X|,  X_L = L - A * D
    X(t+1) = (X_alpha + X_beta + X_delta) / 3
avec a décroissant linéairement de 2 à 0 au fil des itérations.

Choix d'implémentation (documentés) :
- ÉCART ASSUMÉ au code GWO.m d'origine : alpha, beta, delta = les trois
  meilleures solutions DISTINCTES trouvées DEPUIS LE DÉBUT par la meute
  (mémoire élitiste, « save the first three best solutions obtained so far »,
  Mirjalili 2014, section 3.2), mises à jour après l'évaluation de toute la
  meute. GWO.m les met à jour loup par loup avec trois tests successifs et ne
  décale PAS l'ancien alpha vers beta (ni beta vers delta) quand un nouvel
  alpha est trouvé : beta et delta peuvent alors être plus mauvais que des
  solutions déjà vues. Raison : suivre le texte de l'article plutôt qu'un
  détail du code, et garder trois guides distincts. Cet écart n'explique pas
  l'échec sur les fonctions décalées : une transcription littérale de GWO.m
  (tests/reference/gwo_mirjalili.py, écrite par le relecteur) échoue de la
  même façon sur sphere décalée (graines 0 à 7 : 8 sur 8 en version scalaire
  et en version vectorisée ; results/optim/diagnostics/gwo_reference_sphere_dec.csv). Meute de moins de 3 loups : guides manquants = copie du
  dernier guide trouvé.
- Convention de tirage (fixée, testée contre une transcription de référence
  dans tests/test_optim.py) : X0 = rng.uniform(lb, ub, (N, dim)) ; puis à
  chaque itération r1 = rng.random((N, 3, dim)), r2 = rng.random((N, 3, dim)),
  l'axe 1 indexant alpha, beta, delta.
- Positions ramenées dans [lb, ub] par écrêtage (comme le code d'origine).
- Budget d'évaluations respecté EXACTEMENT : l'initialisation consomme au plus
  N évaluations, chaque itération au plus N ; à la dernière itération partielle
  on n'évalue qu'un sous-ensemble aléatoire de loups (tiré du même générateur).
- a(t) = 2 (1 - t / T) pour t = 0..T-1, T = nombre d'itérations de mise à jour
  que permet le budget, T = ceil((budget - N) / N) (même forme que
  ``a = 2 - l * 2 / Max_iter`` du code d'origine).

Branchement d'un contrôleur (phase 2) : ``controller`` est un objet ayant
``reset()`` et ``step(energy, stress, distance) -> (a, taux_migration)``
(voir ``loupgris.common.Controller``). Il est appelé au début de chaque
itération ; il remplace la loi linéaire de a, et pour le multi-meutes son taux
de migration remplace ``migration_rate``.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np

from loupgris.common import OptResult

# Constantes du contrat (CLAUDE.md).
GAIN_REL_TOL = 1e-8      # gain = amélioration > 1e-8 * max(1, |meilleur|)
STRESS_WINDOW = 10       # stress = min(1, itérations sans gain / 10)


class BudgetExhausted(Exception):
    """Levée si l'on tente une évaluation au-delà du budget."""


class BudgetTracker:
    """Enveloppe de f qui compte les évaluations et tient l'historique.

    ``history[i]`` = meilleur score après l'évaluation i+1.
    ``best_x`` est une copie du point évalué ayant donné ``best_f`` (donc
    f(best_x) == best_f exactement pour une f déterministe).
    """

    def __init__(self, f: Callable[[np.ndarray], float], budget: int):
        if int(budget) != budget or budget < 1:
            raise ValueError(f"budget doit être un entier >= 1 (reçu {budget!r})")
        self.f = f
        self.budget = int(budget)
        self.n_evals = 0
        self.history = np.empty(self.budget, dtype=float)
        self.best_f = math.inf
        self.best_x: np.ndarray | None = None

    @property
    def remaining(self) -> int:
        return self.budget - self.n_evals

    @property
    def done(self) -> bool:
        return self.n_evals >= self.budget

    def __call__(self, x: np.ndarray) -> float:
        if self.n_evals >= self.budget:
            raise BudgetExhausted
        x = np.array(x, dtype=float, copy=True)
        y = float(self.f(x))
        if self.best_x is None or y < self.best_f:
            self.best_f = y
            self.best_x = x
        self.history[self.n_evals] = self.best_f
        self.n_evals += 1
        return y

    def result(self) -> OptResult:
        return OptResult(
            best_x=self.best_x.copy(),
            best_f=float(self.best_f),
            history=self.history[: self.n_evals].copy(),
            n_evals=self.n_evals,
        )


def as_bounds(lb: float | np.ndarray, ub: float | np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Convertit (lb, ub) scalaires ou vecteurs en deux vecteurs de taille dim."""
    if int(dim) != dim or dim < 1:
        raise ValueError(f"dim doit être un entier >= 1 (reçu {dim!r})")
    lo = np.broadcast_to(np.asarray(lb, dtype=float), (dim,)).copy()
    hi = np.broadcast_to(np.asarray(ub, dtype=float), (dim,)).copy()
    if not np.all(lo < hi):
        raise ValueError("il faut lb < ub dans toutes les dimensions")
    return lo, hi


def is_gain(prev_best: float, new_best: float) -> bool:
    """Gain au sens du contrat : amélioration > 1e-8 * max(1, |prev_best|)."""
    if not math.isfinite(prev_best):
        return math.isfinite(new_best)
    return (prev_best - new_best) > GAIN_REL_TOL * max(1.0, abs(prev_best))


def _eval_subset(tracker: BudgetTracker, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Évalue les lignes de X dans la limite du budget.

    Renvoie le vecteur des valeurs (inf pour les lignes non évaluées). Si le
    budget restant est inférieur au nombre de lignes, un sous-ensemble
    aléatoire (rng) est évalué : aucune meute n'est favorisée par l'ordre.
    """
    n = X.shape[0]
    out = np.full(n, np.inf)
    if tracker.remaining >= n:
        idx = np.arange(n)
    else:
        idx = np.sort(rng.permutation(n)[: tracker.remaining])
    for i in idx:
        out[i] = tracker(X[i])
    return out


def _update_leaders(Lx: np.ndarray, Lf: np.ndarray, X: np.ndarray, fx: np.ndarray) -> None:
    """Met à jour en place les 3 meilleurs (Lx: (3, dim), Lf: (3,)) avec (X, fx)."""
    cand_f = np.concatenate([Lf, fx])
    cand_x = np.concatenate([Lx, X], axis=0)
    chosen: list[int] = []
    for i in np.argsort(cand_f, kind="stable"):
        if not np.isfinite(cand_f[i]):
            break
        if all(not np.array_equal(cand_x[i], cand_x[j]) for j in chosen):
            chosen.append(int(i))
            if len(chosen) == 3:
                break
    if not chosen:
        return
    while len(chosen) < 3:          # moins de 3 points distincts : on répète
        chosen.append(chosen[-1])
    Lf[:] = cand_f[chosen]
    Lx[:] = cand_x[chosen]


def _mean_dist_to_alpha(X: np.ndarray, pack_of: np.ndarray, Lx: np.ndarray) -> float:
    return float(np.mean(np.linalg.norm(X - Lx[pack_of, 0, :], axis=1)))


def _pack_gwo(
    f: Callable[[np.ndarray], float],
    dim: int,
    lb: float | np.ndarray,
    ub: float | np.ndarray,
    budget: int,
    seed: int,
    pack_sizes: Sequence[int],
    migrate: bool,
    migration_period: int,
    migration_rate: float,
    controller: Any = None,
    log: list | None = None,
) -> OptResult:
    """Noyau commun : P meutes GWO indépendantes, migration en anneau optionnelle."""
    lo, hi = as_bounds(lb, ub, dim)
    pack_sizes = [int(s) for s in pack_sizes]
    if len(pack_sizes) < 1 or min(pack_sizes) < 1:
        raise ValueError("chaque meute doit contenir au moins un loup")
    if migration_period < 1:
        raise ValueError("migration_period doit être >= 1")
    if not 0.0 <= migration_rate <= 1.0:
        raise ValueError("migration_rate doit être dans [0, 1]")

    rng = np.random.default_rng(seed)
    tracker = BudgetTracker(f, budget)
    P = len(pack_sizes)
    N = sum(pack_sizes)
    pack_of = np.repeat(np.arange(P), pack_sizes)
    starts = np.concatenate([[0], np.cumsum(pack_sizes)])

    # Initialisation uniforme dans la boîte.
    X = rng.uniform(lo, hi, size=(N, dim))
    fit = _eval_subset(tracker, X, rng)
    if tracker.done:
        return tracker.result()

    Lx = np.zeros((P, 3, dim))
    Lf = np.full((P, 3), np.inf)
    for p in range(P):
        s, e = starts[p], starts[p + 1]
        _update_leaders(Lx[p], Lf[p], X[s:e], fit[s:e])
    T = math.ceil(tracker.remaining / N)  # itérations de mise à jour possibles
    d0 = _mean_dist_to_alpha(X, pack_of, Lx)
    no_gain = 0
    prev_best = tracker.best_f
    distance = 1.0 if d0 > 0 else 0.0
    if controller is not None:
        controller.reset()

    t = 0
    while not tracker.done:
        energy = tracker.remaining / tracker.budget
        stress = min(1.0, no_gain / STRESS_WINDOW)
        if controller is not None:
            a, rate = controller.step(energy, stress, distance)
            a = float(np.clip(a, 0.0, 2.0))
            rate = float(np.clip(rate, 0.0, 1.0))
        else:
            a = 2.0 * (1.0 - t / T)
            rate = migration_rate

        # Mise à jour vectorisée de tous les loups (chacun guidé par SA meute).
        L = Lx[pack_of]                                  # (N, 3, dim)
        r1 = rng.random((N, 3, dim))
        r2 = rng.random((N, 3, dim))
        A = 2.0 * a * r1 - a
        C = 2.0 * r2
        D = np.abs(C * L - X[:, None, :])
        X = np.clip((L - A * D).mean(axis=1), lo, hi)

        fit = _eval_subset(tracker, X, rng)
        for p in range(P):
            s, e = starts[p], starts[p + 1]
            _update_leaders(Lx[p], Lf[p], X[s:e], fit[s:e])

        n_mig = 0
        if migrate and P > 1 and (t + 1) % migration_period == 0:
            n_mig = _migrate_ring(X, fit, Lx, Lf, starts, rate)

        # Indicateurs du contrôleur (état APRÈS l'itération t, utilisés en t+1).
        gained = is_gain(prev_best, tracker.best_f)
        no_gain = 0 if gained else no_gain + 1
        prev_best = tracker.best_f
        d_raw = _mean_dist_to_alpha(X, pack_of, Lx)
        distance = float(np.clip(d_raw / d0, 0.0, 1.0)) if d0 > 0 else 0.0
        if log is not None:
            log.append({
                "iter": t, "n_evals": tracker.n_evals, "energy": energy,
                "stress": stress, "a": a, "rate": rate, "n_migrants": n_mig,
                "distance": distance, "distance_raw": d_raw, "best_f": tracker.best_f,
            })
        t += 1

    return tracker.result()


def _migrate_ring(X, fit, Lx, Lf, starts, rate) -> int:
    """Migration synchrone en anneau p -> p+1.

    k = round(rate * taille de la meute d'arrivée) migrants : les k meilleurs
    de la meute source (parmi ses guides et ses loups courants) remplacent les
    k plus mauvais loups courants de la meute d'arrivée, dont les guides sont
    mis à jour. Les copies ne coûtent pas d'évaluation (f déterministe, valeur
    connue). Renvoie le nombre total de migrants.
    """
    P = len(starts) - 1
    outgoing = []
    for p in range(P):
        s, e = starts[p], starts[p + 1]
        size_dst = starts[(p + 1) % P + 1] - starts[(p + 1) % P]
        k = min(int(round(rate * size_dst)), size_dst)
        cf = np.concatenate([Lf[p], fit[s:e]])
        cx = np.concatenate([Lx[p], X[s:e]], axis=0)
        # Retire les doublons exacts (un guide peut aussi être un loup courant).
        _, uniq = np.unique(cx, axis=0, return_index=True)
        uniq = uniq[np.isfinite(cf[uniq])]
        best = uniq[np.argsort(cf[uniq], kind="stable")][:k]
        outgoing.append((cx[best].copy(), cf[best].copy()))
    total = 0
    for p in range(P):
        q = (p + 1) % P
        mx, mf = outgoing[p]
        k = len(mf)
        if k == 0:
            continue
        s, e = starts[q], starts[q + 1]
        worst = s + np.argsort(-fit[s:e], kind="stable")[:k]
        X[worst] = mx
        fit[worst] = mf
        _update_leaders(Lx[q], Lf[q], mx, mf)
        total += k
    return total


def gwo_optimize(
    f: Callable[[np.ndarray], float],
    dim: int,
    lb: float | np.ndarray,
    ub: float | np.ndarray,
    budget: int,
    seed: int,
    n_wolves: int = 30,
    controller: Any = None,
    log: list | None = None,
    **kw: Any,
) -> OptResult:
    """GWO standard (Mirjalili 2014), minimisation, budget exact.

    Paramètres (kw)
    ---------------
    n_wolves : taille de la meute (30 dans Mirjalili 2014).
    controller : objet ``reset()/step(energy, stress, distance) -> (a, taux)``
        qui fournit a à chaque itération (le taux est ignoré : une seule meute).
    log : liste optionnelle ; si fournie, reçoit un dict par itération
        (energy, stress, distance, a, best_f, ...).
    """
    if kw:
        raise TypeError(f"arguments inconnus pour gwo_optimize : {sorted(kw)}")
    return _pack_gwo(f, dim, lb, ub, budget, seed, pack_sizes=[n_wolves],
                     migrate=False, migration_period=1, migration_rate=0.0,
                     controller=controller, log=log)


def multipack_optimize(
    f: Callable[[np.ndarray], float],
    dim: int,
    lb: float | np.ndarray,
    ub: float | np.ndarray,
    budget: int,
    seed: int,
    n_packs: int = 3,
    pack_size: int = 10,
    migrate: bool = True,
    migration_period: int = 10,
    migration_rate: float = 0.1,
    controller: Any = None,
    log: list | None = None,
    **kw: Any,
) -> OptResult:
    """GWO multi-meutes : ``n_packs`` meutes GWO, migration périodique en anneau.

    Chaque meute suit ses propres alpha/beta/delta ; a est commun (même
    itération). Toutes les ``migration_period`` itérations, chaque meute envoie
    ses round(migration_rate * pack_size) meilleurs à la suivante (anneau),
    qui remplacent ses plus mauvais loups.

    Valeurs par défaut (non réglées) : 3 meutes de 10 = 30 loups au total,
    comme la population du GWO de Mirjalili 2014 ; migration de 10 % toutes
    les 10 itérations, ordres de grandeur usuels des modèles en îles
    (Cantú-Paz 2000 ; Alba & Tomassini 2002).

    Ablation : ``migrate=False`` donne des meutes indépendantes ;
    ``n_packs=1`` redonne le GWO standard.
    Contrôleur : son taux de migration remplace ``migration_rate`` (appliqué
    aux époques de migration) et son a remplace la loi linéaire.
    """
    if kw:
        raise TypeError(f"arguments inconnus pour multipack_optimize : {sorted(kw)}")
    if n_packs < 1:
        raise ValueError("n_packs doit être >= 1")
    return _pack_gwo(f, dim, lb, ub, budget, seed, pack_sizes=[pack_size] * n_packs,
                     migrate=migrate, migration_period=migration_period,
                     migration_rate=migration_rate, controller=controller, log=log)
