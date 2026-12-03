"""Équation de réaction-diffusion du marquage olfactif, en 2D.

    ∂c/∂t = D Δc − λ c + s(x, y),   (x, y) ∈ [0, L]²,
    flux nul aux bords (Neumann homogène) : ∂c/∂n = 0.

c : concentration de marque olfactive ; D : diffusion ; λ : évaporation /
dégradation ; s ≥ 0 : dépôt (constant dans le temps). Modèle SYNTHÉTIQUE
d'illustration : aucun paramètre n'est estimé sur de vrais loups.

Discrétisation
--------------
- Grille à centres de mailles (volumes finis) : N × N mailles de côté
  h = L / N, centres x_i = (i + 1/2) h, i = 0..N−1.
- Laplacien à 5 points : (c_E + c_W + c_N + c_S − 4 c) / h².
- Neumann : maille fantôme égale à la maille de bord (c_{−1} = c_0,
  c_N = c_{N−1}), soit un flux nul à travers chaque face du bord. La masse
  h² Σ c est alors exactement conservée si λ = 0 et s = 0.
- Euler explicite : c^{n+1} = c^n + Δt (D Δ_h c^n − λ c^n + s).
- Condition imposée : Δt ≤ 1 / (4D/h² + λ). Elle rend positif le coefficient
  de c_ij dans la mise à jour (1 − Δt(4D/h² + λ) ≥ 0), d'où la positivité
  (principe du maximum discret) et la stabilité.

Modes propres (servent aux tests) : cos(kπx/L) cos(mπy/L), échantillonné aux
centres des mailles, est un vecteur propre EXACT du laplacien discret de
Neumann, de valeur propre −(4/h²)[sin²(kπh/2L) + sin²(mπh/2L)].
"""

from __future__ import annotations

import numpy as np


def grid(N: int, L: float = 1.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Centres des mailles : X, Y (N, N), indexation 'ij' (axe 0 = x), et h."""
    h = L / N
    x = (np.arange(N) + 0.5) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    return X, Y, h


def dt_limit(D: float, h: float, lam: float = 0.0) -> float:
    """Pas de temps maximal autorisé : 1 / (4 D / h² + λ)."""
    return 1.0 / (4.0 * D / h**2 + lam)


def stability_limit_exact(D: float, h: float, lam: float, N: int) -> float:
    """Seuil de stabilité de von Neumann EXACT pour cette grille de Neumann.

    Le mode le plus raide (k = m = N − 1) a pour valeur propre de D Δ_h − λ :
    −(λ + 8 D/h² cos²(π / 2N)). Le schéma explicite est stable (|g| ≤ 1) ssi
    Δt ≤ 2 / (λ + 8 D/h² cos²(π/2N)). Ce seuil est un peu au-dessus de
    ``dt_limit`` (qui garantit en plus la positivité).
    """
    return 2.0 / (lam + 8.0 * D / h**2 * np.cos(np.pi / (2 * N)) ** 2)


def laplacian_neumann(c: np.ndarray, h: float) -> np.ndarray:
    """Laplacien à 5 points avec flux nul aux bords (mailles fantômes miroirs)."""
    p = np.pad(c, 1, mode="edge")
    return (p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2] - 4.0 * c) / h**2


def step(c: np.ndarray, D: float, lam: float, s, h: float, dt: float) -> np.ndarray:
    """Un pas d'Euler explicite."""
    return c + dt * (D * laplacian_neumann(c, h) - lam * c + s)


def solve(c0: np.ndarray, D: float, lam: float, s, h: float, dt: float, n_steps: int,
          allow_unstable: bool = False, monitor: bool = False):
    """Intègre ``n_steps`` pas de Δt depuis c0.

    Refuse Δt > 1/(4D/h² + λ) sauf si ``allow_unstable=True`` (démonstration
    de l'instabilité). Avec ``monitor=True``, renvoie aussi un dict de séries
    (longueur n_steps + 1) : masse h² Σ c, min, max, max |c|.
    """
    if D < 0 or lam < 0 or dt <= 0 or h <= 0:
        raise ValueError("paramètres invalides (D, λ ≥ 0 ; Δt, h > 0)")
    lim = dt_limit(D, h, lam)
    if dt > lim * (1.0 + 1e-12) and not allow_unstable:
        raise ValueError(f"Δt = {dt:.3e} > limite 1/(4D/h² + λ) = {lim:.3e}")
    c = np.array(c0, dtype=float, copy=True)
    s = np.broadcast_to(np.asarray(s, dtype=float), c.shape) if np.ndim(s) else float(s)
    if monitor:
        hist = {k: np.empty(n_steps + 1) for k in ("mass", "min", "max", "maxabs")}

        def rec(i, c):
            hist["mass"][i] = h**2 * c.sum()
            hist["min"][i] = c.min()
            hist["max"][i] = c.max()
            hist["maxabs"][i] = np.abs(c).max()

        rec(0, c)
    for n in range(n_steps):
        c = step(c, D, lam, s, h, dt)
        if monitor:
            rec(n + 1, c)
    return (c, hist) if monitor else c


# ---------------------------------------------------------------------------
# Solutions de référence (mode cosinus, s = 0)
# ---------------------------------------------------------------------------

def cosine_mode(X: np.ndarray, Y: np.ndarray, k: int, m: int, L: float = 1.0) -> np.ndarray:
    return np.cos(k * np.pi * X / L) * np.cos(m * np.pi * Y / L)


def analytic_cosine(X, Y, t, D, lam, k, m, L: float = 1.0) -> np.ndarray:
    """Solution exacte du problème continu (s = 0), compatible Neumann :
    c = cos(kπx/L) cos(mπy/L) exp(−(D (k² + m²) π² / L² + λ) t)."""
    rate = D * (k**2 + m**2) * np.pi**2 / L**2 + lam
    return cosine_mode(X, Y, k, m, L) * np.exp(-rate * t)


def discrete_eigenvalue(D, lam, h, k, m, L: float = 1.0) -> float:
    """Valeur propre de D Δ_h − λ sur le mode (k, m) de la grille de Neumann."""
    return -D * 4.0 / h**2 * (np.sin(k * np.pi * h / (2 * L)) ** 2
                              + np.sin(m * np.pi * h / (2 * L)) ** 2) - lam


def semidiscrete_cosine(X, Y, t, D, lam, h, k, m, L: float = 1.0) -> np.ndarray:
    """Solution exacte du problème discrétisé en ESPACE seulement (temps continu)."""
    return cosine_mode(X, Y, k, m, L) * np.exp(discrete_eigenvalue(D, lam, h, k, m, L) * t)


def fully_discrete_cosine(X, Y, n, dt, D, lam, h, k, m, L: float = 1.0) -> np.ndarray:
    """Solution exacte du schéma complet après n pas : (1 + Δt μ_h)^n × mode."""
    g = 1.0 + dt * discrete_eigenvalue(D, lam, h, k, m, L)
    return cosine_mode(X, Y, k, m, L) * g**n
