"""Diagnostic EXPLORATOIRE : GWO littéral (GWO.m) vs variante invariante par translation.

Écrit par l'agent relecteur lors de la relecture de la phase 1 ; intégré au
dépôt par optim (chemins adaptés, sortie CSV ajoutée, contenu algorithmique
inchangé).

SYNTHÉTIQUE (fonction de test sphere décalée, D = 10, budget 1e5, N = 30).
Variante « invariante » : D = |C * (L - X)| au lieu de D = |C * L - X|
(Mirjalili 2014). Elle sert UNIQUEMENT à étayer l'hypothèse selon laquelle
le terme C * L (coordonnées absolues du guide) cause la dégradation du GWO
quand l'optimum n'est pas en 0. Ce n'est pas un algorithme du projet.

Usage depuis la racine du projet :
    .venv/bin/python experiments/diagnostics/gwo_invariant.py [--seeds 0 1 2 3 4 5]
        [--modes literal invariant vec]
Sortie : results/optim/diagnostics/gwo_reference_sphere_dec.csv
    literal   = transcription scalaire de GWO.m (tests/reference/gwo_mirjalili.py, ~8 s/graine)
    vec       = même algorithme vectorisé (ordre des tirages différent)
    invariant = variante D = |C (L - X)|
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from loupgris.benchmarks import make_benchmark  # noqa: E402
from tests.reference.gwo_mirjalili import ref_gwo, ref_gwo_vec  # noqa: E402


def gwo_invariant(fobj, dim, lb, ub, N, max_iter, seed):
    """Variante invariante par translation : D = |C*(L - X)| (diagnostic seulement)."""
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
            Xs.append(L - A*np.abs(C*(L - Pos)))
        Pos = sum(Xs) / 3
    return AS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(6)))
    ap.add_argument("--modes", nargs="+", default=["literal", "vec", "invariant"],
                    choices=["literal", "vec", "invariant"])
    args = ap.parse_args()
    D, B, N = 10, 100_000, 30
    T = B // N
    rows = []
    for mode in args.modes:
        for s in args.seeds:
            f = make_benchmark("sphere", D, shifted=True, seed=s)
            t = time.time()
            if mode == "literal":
                v = ref_gwo(f, D, f.lb, f.ub, N, T, s)[0]
            elif mode == "vec":
                v = ref_gwo_vec(f, D, f.lb, f.ub, N, T, s)[0]
            else:
                v = gwo_invariant(f, D, f.lb, f.ub, N, T, s)
            dt = time.time() - t
            rows.append({"version": mode, "graine": s, "erreur_sphere_dec": float(v),
                         "echec_seuil_1e-6": bool(v > 1e-6), "duree_s": round(dt, 2)})
            print(mode, s, f"{v:.3e}", f"{dt:.1f}s", flush=True)
    out = ROOT / "results" / "optim" / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "gwo_reference_sphere_dec.csv", index=False)
    print(f"Écrit : {out / 'gwo_reference_sphere_dec.csv'}")


if __name__ == "__main__":
    main()
