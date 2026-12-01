"""Contrats partagés du projet « Loup gris » (voir CLAUDE.md).

Ce module ne contient que les contrats communs à tous les modules :
constantes d'états / actions / colonnes de traces, structure de résultat
d'optimisation et protocoles de l'optimiseur et du contrôleur.

Biologie : la hiérarchie alpha / beta / delta utilisée par le GWO est une
abstraction algorithmique (Mech 1999 : une meute sauvage est une famille).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

# États comportementaux (ordre conservé, utilisé comme indice).
STATES: tuple[str, ...] = ("repos", "recherche", "traque", "attaque")

# Actions possibles (ordre conservé, utilisé comme indice).
ACTIONS: tuple[str, ...] = ("chercher", "approcher", "encercler", "attaquer", "se_reposer")

# Colonnes des traces GPS. `timestamp` est exprimé en UTC.
TRACK_COLUMNS: tuple[str, ...] = ("wolf_id", "timestamp", "lat", "lon")


@dataclass
class OptResult:
    """Résultat d'un optimiseur (problème de MINIMISATION).

    Attributs
    ---------
    best_x : np.ndarray
        Meilleur point trouvé (forme (dim,)).
    best_f : float
        Valeur de f en best_x (plus petite valeur évaluée).
    history : np.ndarray
        Meilleur score (minimum courant) après chaque évaluation de f ;
        donc len(history) == n_evals et history est non croissant.
    n_evals : int
        Nombre d'évaluations de f effectivement réalisées (== budget).
    """

    best_x: np.ndarray
    best_f: float
    history: np.ndarray
    n_evals: int


@runtime_checkable
class Optimizer(Protocol):
    """Contrat d'un optimiseur : ``(f, dim, lb, ub, budget, seed, **kw) -> OptResult``.

    Noms imposés (pas de nom générique ``optimize``), tous avec cette signature :
    ``loupgris.gwo.gwo_optimize``, ``loupgris.gwo.multipack_optimize``,
    ``loupgris.baselines.pso_optimize``, ``loupgris.baselines.random_search``.

    - Minimisation de ``f : np.ndarray (dim,) -> float`` sur la boîte [lb, ub]^dim
      (lb, ub scalaires ou tableaux de taille dim).
    - Le budget d'évaluations de f est respecté EXACTEMENT : n_evals == budget
      et len(history) == budget.
    - Tout l'aléa passe uniquement par ``np.random.default_rng(seed)``.
    """

    def __call__(
        self,
        f: Callable[[np.ndarray], float],
        dim: int,
        lb: float | np.ndarray,
        ub: float | np.ndarray,
        budget: int,
        seed: int,
        **kw: Any,
    ) -> OptResult: ...


@runtime_checkable
class Controller(Protocol):
    """Contrat d'un contrôleur des paramètres du GWO.

    Utilisation : ``reset()`` puis, à chaque itération,
    ``step(energy, stress, distance) -> (a, taux_migration)``.

    Entrées
    -------
    energy : float
        Fraction de budget restante, dans [0, 1].
    stress : float
        min(1, itérations sans gain / 10), dans [0, 1]. Un « gain » est une
        amélioration du meilleur score strictement supérieure à
        1e-8 * max(1, |meilleur|) (meilleur = meilleur score avant l'itération).
    distance : float
        Moyenne, sur tous les loups, de la distance euclidienne de chaque loup
        à l'alpha de SA meute, divisée par la valeur de cette même moyenne à
        la première itération (après l'initialisation), puis bornée à [0, 1]
        (0 si la valeur initiale est nulle). La division par la diagonale du
        domaine a été écartée : elle reste souvent très petite.

    Sorties
    -------
    (a, taux_migration) : tuple[float, float]
        a dans [0, 2], taux_migration dans [0, 1].
    """

    def reset(self) -> None: ...

    def step(self, energy: float, stress: float, distance: float) -> tuple[float, float]: ...
