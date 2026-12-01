"""Fonctions de test (minimisation), versions non décalées et décalées.

Définitions et domaines : Yao, Liu & Lin (1999) / Mirjalili et al. (2014),
tableaux 1-2 (F1 sphere [-100,100], F5 rosenbrock [-30,30], F9 rastrigin
[-5.12,5.12], F10 ackley [-32,32], F11 griewank [-600,600]). Toutes ont
f* = 0.

Décalage (Niu et al. 2019 : le GWO est biaisé vers l'origine, ses bons
résultats sur des fonctions dont l'optimum est en 0 ne se transfèrent pas aux
mêmes fonctions décalées) :
- version décalée : optimum déplacé en o, vecteur tiré uniformément dans
  [0.8 lb, 0.8 ub]^dim, donc strictement à l'intérieur du domaine
  (convention proche des bancs CEC) ;
- o est tiré par un générateur DÉDIÉ
  ``np.random.default_rng((seed, SHIFT_STREAM, indice_fonction))``, distinct
  du flux ``default_rng(seed)`` des algorithmes : à graine égale, tous les
  algorithmes voient exactement le même problème ; d'une graine à l'autre le
  décalage change.

Cas de Rosenbrock : sa version non décalée a son optimum en (1, ..., 1), pas
en 0. On la garde telle quelle (définition standard) ; la version décalée
place l'optimum en o via f(x) = rosen(x - o + 1). Pour l'analyse du biais vers
l'origine, (1, ..., 1) est très proche du centre (distance sqrt(dim), soit
~3 % de la demi-diagonale du domaine [-30,30]^dim) : un algorithme attiré par
l'origine y est donc presque « aidé », mais l'origine elle-même n'est pas
optimale (rosen(0) = dim - 1). On mesure donc le biais par la position finale
(fraction du chemin x* -> 0 parcourue), pas seulement par le score.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SHIFT_STREAM = 20190  # étiquette du flux de décalage (Niu et al. 2019)
SHIFT_FRACTION = 0.8  # o ~ U(0.8 lb, 0.8 ub)
_E = float(np.exp(1.0))

FUNCTIONS: tuple[str, ...] = ("sphere", "rosenbrock", "rastrigin", "ackley", "griewank")
DOMAINS: dict[str, tuple[float, float]] = {
    "sphere": (-100.0, 100.0),
    "rosenbrock": (-30.0, 30.0),
    "rastrigin": (-5.12, 5.12),
    "ackley": (-32.0, 32.0),
    "griewank": (-600.0, 600.0),
}


# Fonctions de base, écrites pour valoir EXACTEMENT 0 à leur optimum.
def sphere(z: np.ndarray) -> float:
    return float(np.sum(z * z))


def rosenbrock(z: np.ndarray) -> float:
    return float(np.sum(100.0 * (z[1:] - z[:-1] ** 2) ** 2 + (z[:-1] - 1.0) ** 2))


def rastrigin(z: np.ndarray) -> float:
    return float(np.sum(z * z + 10.0 * (1.0 - np.cos(2.0 * np.pi * z))))


def ackley(z: np.ndarray) -> float:
    t1 = -20.0 * np.exp(-0.2 * np.sqrt(np.mean(z * z)))
    t2 = -np.exp(np.mean(np.cos(2.0 * np.pi * z)))
    return float((t1 + 20.0) + (t2 + _E))


def griewank(z: np.ndarray) -> float:
    i = np.arange(1, z.size + 1, dtype=float)
    return float(np.sum(z * z) / 4000.0 + (1.0 - np.prod(np.cos(z / np.sqrt(i)))))


_BASE = {"sphere": sphere, "rosenbrock": rosenbrock, "rastrigin": rastrigin,
         "ackley": ackley, "griewank": griewank}
# Optimum de la fonction de base dans les coordonnées z.
_BASE_ZSTAR = {"sphere": 0.0, "rosenbrock": 1.0, "rastrigin": 0.0, "ackley": 0.0, "griewank": 0.0}


def shift_vector(name: str, dim: int, seed: int) -> np.ndarray:
    """Vecteur de décalage o (position de l'optimum) pour (fonction, graine)."""
    lb, ub = DOMAINS[name]
    rng = np.random.default_rng((int(seed), SHIFT_STREAM, FUNCTIONS.index(name)))
    return rng.uniform(SHIFT_FRACTION * lb, SHIFT_FRACTION * ub, size=dim)


@dataclass(frozen=True)
class Benchmark:
    """Problème de test appelable : f(x) -> float, avec optimum connu."""

    name: str
    dim: int
    shifted: bool
    lb: float
    ub: float
    x_star: np.ndarray = field(repr=False)
    f_star: float = 0.0

    @property
    def label(self) -> str:
        return f"{self.name}{'_dec' if self.shifted else ''}"

    def __call__(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        if self.shifted:
            z = (x - self.x_star) + _BASE_ZSTAR[self.name]
        else:
            z = x
        return _BASE[self.name](z)


def make_benchmark(name: str, dim: int, shifted: bool = False, seed: int | None = None) -> Benchmark:
    """Construit un benchmark. ``seed`` est requis pour une version décalée."""
    if name not in _BASE:
        raise ValueError(f"fonction inconnue : {name}")
    lb, ub = DOMAINS[name]
    if shifted:
        if seed is None:
            raise ValueError("une version décalée exige une graine")
        x_star = shift_vector(name, dim, seed)
    else:
        x_star = np.full(dim, _BASE_ZSTAR[name])
    return Benchmark(name=name, dim=dim, shifted=shifted, lb=lb, ub=ub, x_star=x_star, f_star=0.0)
