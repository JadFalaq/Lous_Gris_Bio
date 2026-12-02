"""Diagnostic EXPLORATOIRE : effet du traitement du bord sur le PSO (rosenbrock décalé).

Écrit par l'agent relecteur lors de la relecture de la phase 1 ; intégré au
dépôt par optim (chemins adaptés, graines en argument, sortie CSV ajoutée,
contenu algorithmique inchangé).

SYNTHÉTIQUE. Compare, à graine égale :
- projet     : ``pso_optimize`` (écrêtage de la position, vitesse mise à 0) ;
- reflect    : bord réfléchissant (position réfléchie, vitesse inversée) ;
- clip_keepV : écrêtage de la position, vitesse conservée.
Le PSO du projet n'est PAS modifié : ce script documente un artefact.

Usage depuis la racine du projet :
    .venv/bin/python experiments/diagnostics/pso_bord.py [graines...]   (défaut : 20 28)
Sortie : results/optim/diagnostics/pso_bord.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from loupgris.baselines import PSO_C1, PSO_C2, PSO_CHI, pso_optimize  # noqa: E402
from loupgris.benchmarks import make_benchmark  # noqa: E402
from loupgris.gwo import BudgetTracker, _eval_subset  # noqa: E402


def pso_var(f, dim, lo, hi, budget, seed, mode):
    lo = np.full(dim, lo); hi = np.full(dim, hi)
    rng = np.random.default_rng(seed); tr = BudgetTracker(f, budget); n = 30; vmax = hi - lo
    X = rng.uniform(lo, hi, (n, dim)); V = (rng.uniform(lo, hi, (n, dim)) - X) / 2
    fx = _eval_subset(tr, X, rng); P = X.copy(); Pf = fx.copy()
    while not tr.done:
        G = P[np.argmin(Pf)]
        V = PSO_CHI * (V + PSO_C1 * rng.random((n, dim)) * (P - X) + PSO_C2 * rng.random((n, dim)) * (G - X))
        V = np.clip(V, -vmax, vmax); X = X + V
        out = (X < lo) | (X > hi)
        if mode == "reflect":
            X = np.where(X < lo, 2*lo - X, X); X = np.where(X > hi, 2*hi - X, X); X = np.clip(X, lo, hi); V[out] *= -1
        elif mode == "clip_keepV":
            X = np.clip(X, lo, hi)
        fx = _eval_subset(tr, X, rng); b = fx < Pf; P[b] = X[b]; Pf[b] = fx[b]
    return tr.best_f


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1:]] or [20, 28]
    rows = []
    for s in seeds:
        f = make_benchmark("rosenbrock", 10, shifted=True, seed=s)
        r = {"graine": s,
             "projet": pso_optimize(f, 10, f.lb, f.ub, 100000, s).best_f,
             "reflect": pso_var(f, 10, f.lb, f.ub, 100000, s, "reflect"),
             "clip_keepV": pso_var(f, 10, f.lb, f.ub, 100000, s, "clip_keepV")}
        rows.append(r)
        print(s, "projet", f"{r['projet']:.3g}", "reflect", f"{r['reflect']:.3g}",
              "clip_keepV", f"{r['clip_keepV']:.3g}", flush=True)
    out = ROOT / "results" / "optim" / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "pso_bord.csv", index=False)
    print(f"Écrit : {out / 'pso_bord.csv'}")
