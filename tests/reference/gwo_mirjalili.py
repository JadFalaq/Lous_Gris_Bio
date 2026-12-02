"""GWO de référence : transcription littérale du GWO.m de Mirjalili (2014).

Écrit par l'agent relecteur lors de la relecture de la phase 1 ; intégré au
dépôt par optim (chemins adaptés, contenu algorithmique inchangé).

Ce module n'est PAS un test pytest (nom sans préfixe ``test_``) : c'est une
référence indépendante, utilisée par ``experiments/diagnostics/gwo_invariant.py``.

Différences avec ``loupgris.gwo.gwo_optimize`` (voir sa docstring) :
- guides mis à jour loup par loup, sans décaler l'ancien alpha vers beta
  (comportement de GWO.m) ; le projet garde les 3 meilleures solutions
  distinctes depuis le début ;
- budget = N * max_iter évaluations (pas de dernière itération partielle) ;
- ordre des tirages aléatoires différent (les trajectoires ne coïncident pas).

Usage depuis la racine du projet :
    .venv/bin/python tests/reference/gwo_mirjalili.py [fonction] [graines...]
compare ``ref_gwo_vec`` et ``gwo_optimize`` (D = 10, budget 1e5, N = 30).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from loupgris.benchmarks import make_benchmark  # noqa: E402
from loupgris.gwo import gwo_optimize  # noqa: E402


def ref_gwo(fobj, dim, lb, ub, N, max_iter, seed):
    rng = np.random.default_rng(seed)
    Alpha_pos = np.zeros(dim); Alpha_score = np.inf
    Beta_pos = np.zeros(dim); Beta_score = np.inf
    Delta_pos = np.zeros(dim); Delta_score = np.inf
    Pos = rng.random((N, dim)) * (ub - lb) + lb
    l = 0; nev = 0
    while l < max_iter:
        for i in range(N):
            Pos[i] = np.clip(Pos[i], lb, ub)
            fit = fobj(Pos[i]); nev += 1
            if fit < Alpha_score:
                Alpha_score = fit; Alpha_pos = Pos[i].copy()
            if fit > Alpha_score and fit < Beta_score:
                Beta_score = fit; Beta_pos = Pos[i].copy()
            if fit > Alpha_score and fit > Beta_score and fit < Delta_score:
                Delta_score = fit; Delta_pos = Pos[i].copy()
        a = 2 - l * (2 / max_iter)
        for i in range(N):
            for j in range(dim):
                r1, r2 = rng.random(), rng.random()
                A1 = 2*a*r1 - a; C1 = 2*r2
                X1 = Alpha_pos[j] - A1*abs(C1*Alpha_pos[j] - Pos[i, j])
                r1, r2 = rng.random(), rng.random()
                A2 = 2*a*r1 - a; C2 = 2*r2
                X2 = Beta_pos[j] - A2*abs(C2*Beta_pos[j] - Pos[i, j])
                r1, r2 = rng.random(), rng.random()
                A3 = 2*a*r1 - a; C3 = 2*r2
                X3 = Delta_pos[j] - A3*abs(C3*Delta_pos[j] - Pos[i, j])
                Pos[i, j] = (X1 + X2 + X3) / 3
        l += 1
    return Alpha_score, Alpha_pos, nev


def ref_gwo_vec(fobj, dim, lb, ub, N, max_iter, seed):
    """Meme algorithme, vectorise (rapide), leaders sequentiels identiques."""
    rng = np.random.default_rng(seed)
    AP = np.zeros(dim); AS = np.inf; BP = np.zeros(dim); BS = np.inf; DP = np.zeros(dim); DS = np.inf
    Pos = rng.random((N, dim)) * (ub - lb) + lb
    for l in range(max_iter):
        Pos = np.clip(Pos, lb, ub)
        for i in range(N):
            fit = fobj(Pos[i])
            if fit < AS: AS = fit; AP = Pos[i].copy()
            if AS < fit < BS: BS = fit; BP = Pos[i].copy()
            if fit > AS and fit > BS and fit < DS: DS = fit; DP = Pos[i].copy()
        a = 2 - l * (2 / max_iter)
        Xs = []
        for L in (AP, BP, DP):
            r1 = rng.random((N, dim)); r2 = rng.random((N, dim))
            A = 2*a*r1 - a; C = 2*r2
            Xs.append(L - A*np.abs(C*L - Pos))
        Pos = sum(Xs) / 3
    return AS, AP


if __name__ == "__main__":
    D, B, N = 10, 100_000, 30
    T = B // N
    seeds = [int(s) for s in sys.argv[2:]] if len(sys.argv) > 2 else list(range(10))
    fn = sys.argv[1] if len(sys.argv) > 1 else "sphere"
    for sh in (False, True):
        for s in seeds:
            f = make_benchmark(fn, D, shifted=sh, seed=s)
            ref, _ = ref_gwo_vec(f, D, f.lb, f.ub, N, T, s)
            proj = gwo_optimize(f, D, f.lb, f.ub, B, s).best_f
            print(f"{fn} shifted={sh} seed={s:2d}  ref={ref:.3e}  projet={proj:.3e}", flush=True)
