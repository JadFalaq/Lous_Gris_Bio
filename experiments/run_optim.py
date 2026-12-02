"""Phase 1 : campagne de comparaison GWO / multi-meutes / PSO / recherche aléatoire.

Usage :
    .venv/bin/python experiments/run_optim.py --quick        # 3 graines, petit budget
    .venv/bin/python experiments/run_optim.py                # protocole complet
    .venv/bin/python experiments/run_optim.py --reanalyse    # recalcule tables, tests,
        # figures et NOTES depuis results/optim/runs_par_graine.csv (aucun run)
    .venv/bin/python experiments/run_optim.py --diagnostic [--quick]
        # diagnostic EXPLORATOIRE : sphere, optimum à 0/10/25/50/75/90 % de la demi-largeur

Protocole complet (fixé AVANT d'exécuter la campagne) :
- dimension D = 10 et budget = 10 000 * D = 100 000 évaluations par run,
  convention des bancs CEC (Suganthan et al. 2005, « Problem definitions and
  evaluation criteria for the CEC 2005 special session », MaxFES = 10^4 D) ;
  D = 10 est la plus petite dimension CEC, ce qui rend 1 800 runs
  faisables en temps raisonnable avec des évaluations scalaires en Python ;
- 30 graines (0..29), même budget pour tous les algorithmes ;
- 5 fonctions x {non décalée, décalée} = 10 problèmes ;
- erreur = f(best_x) - f* ; pour les tests et les rangs, une erreur < 1e-8
  est comptée comme 0 (convention CEC 2005) ;
- seuil d'ÉCHEC (fixé avant les résultats) : erreur finale > 1e-6 pour
  sphere, > 1e-2 pour rosenbrock, rastrigin, ackley, griewank ; ce sont les
  niveaux de précision « fixed accuracy level » de CEC 2005 (1e-6 pour les
  fonctions unimodales F1-F5, 1e-2 pour F6-F25, dont Rosenbrock F6).
- modes d'échec (règle fixée avant les résultats) :
    * « stagnation » : erreur finale >= 0.9 x erreur à mi-budget (moins de
      10 % de gain sur la seconde moitié) ;
        - « convergence prématurée » si, en plus, la distance normalisée des
          loups / particules à leur guide est < 1e-3 à mi-budget (population
          déjà effondrée) ;
        - sinon « stagnation (diversité conservée) » ;
    * « progression lente » : encore > 10 % de gain sur la seconde moitié,
      mais seuil non atteint. Pour PSO et RS, cela suggère un budget trop
      court ; PAS pour les variantes GWO, dont a(t) est indexé sur le budget :
      leur dernière descente est programmée par a -> 0 et aurait lieu plus tôt
      avec un budget plus petit (« progression lente » ne veut donc pas dire
      qu'un budget plus grand suffirait).

Famille de comparaisons principales (désignée APRÈS avoir vu les résultats
de la campagne, bien que ces comparaisons figurent au plan initial) :
GWO vs PSO, MP-3x10 vs GWO, MP-3x10 vs MP-3x10-sansmig, GWO-10 vs GWO, sur
les 10 problèmes = 40 Wilcoxon, Holm sur ces 40. Tout le reste est
exploratoire.
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from loupgris.baselines import pso_optimize, random_search  # noqa: E402
from loupgris.benchmarks import DOMAINS, FUNCTIONS, Benchmark, make_benchmark, shift_vector  # noqa: E402
from loupgris.gwo import gwo_optimize, multipack_optimize  # noqa: E402
from loupgris.stats import StatLedger, friedman, holm, wilcoxon_paired  # noqa: E402

# --------------------------------------------------------------- protocole
DIM = 10
BUDGET = 10_000 * DIM
SEEDS = list(range(30))
QUICK_SEEDS = [0, 1, 2]
QUICK_BUDGET = 3_000
ZERO_TOL = 1e-8                          # CEC 2005 : erreur < 1e-8 -> 0
FAIL_THRESHOLD = {"sphere": 1e-6, "rosenbrock": 1e-2, "rastrigin": 1e-2,
                  "ackley": 1e-2, "griewank": 1e-2}
STAG_RATIO = 0.9                         # < 10 % de gain sur la 2e moitié
COLLAPSE_DIST = 1e-3                     # distance normalisée à mi-budget
ALPHA = 0.05
N_CHECKPOINTS = 201

# Algorithmes : nom -> (fonction, kwargs). Même budget pour tous.
ALGOS: dict[str, tuple] = {
    "GWO": (gwo_optimize, {}),                                     # 1 meute de 30
    "GWO-10": (gwo_optimize, {"n_wolves": 10}),                    # 1 meute de 10
    "MP-3x10-sansmig": (multipack_optimize, {"migrate": False}),   # 3 x 10 indépendantes
    "MP-3x10": (multipack_optimize, {}),                           # 3 x 10 + migration
    "PSO": (pso_optimize, {}),
    "RS": (random_search, {}),
}
MAIN = ["GWO", "MP-3x10", "PSO", "RS"]
ABLATION = ["GWO", "GWO-10", "MP-3x10-sansmig", "MP-3x10"]
# Contrastes de l'ablation (a, b, ce que mesure la comparaison).
ABLATION_CONTRASTS = [
    ("MP-3x10", "MP-3x10-sansmig", "effet de la migration (meutes de 10, itérations égales)"),
    ("MP-3x10-sansmig", "GWO", "1 meute de 30 vs 3 meutes indépendantes de 10 (itérations égales)"),
    ("GWO-10", "GWO", "taille de meute 10 vs 30 (budget égal, 3x plus d'itérations pour GWO-10)"),
]
# Famille principale (désignée après lecture des résultats, cf. docstring).
MAIN_COMPARISONS = [("GWO", "PSO"), ("MP-3x10", "GWO"), ("MP-3x10", "MP-3x10-sansmig"), ("GWO-10", "GWO")]
# Diagnostic exploratoire du décalage.
DIAG_LEVELS = [0.0, 0.10, 0.25, 0.50, 0.75, 0.90]   # |o_j| = niveau x demi-largeur du domaine
DIAG_STREAM = 31415                      # flux dédié aux signes de o (distinct des algorithmes)
DIAG_ALGOS = ["GWO", "PSO"]
COLORS = {"GWO": "#1f77b4", "MP-3x10": "#d62728", "PSO": "#2ca02c", "RS": "#7f7f7f",
          "GWO-10": "#9467bd", "MP-3x10-sansmig": "#ff7f0e"}


def problem_label(fn: str, shifted: bool) -> str:
    return f"{fn}_{'dec' if shifted else 'nondec'}"


# ----------------------------------------------------------------- un run
def run_one(task: tuple) -> dict:
    algo, fn, shifted, seed, budget = task
    opt, kw = ALGOS[algo]
    f = make_benchmark(fn, DIM, shifted=shifted, seed=seed)
    log: list | None = [] if algo != "RS" else None
    t0 = time.perf_counter()
    res = opt(f, DIM, f.lb, f.ub, budget, seed, **kw, **({"log": log} if log is not None else {}))
    dt = time.perf_counter() - t0
    assert res.n_evals == budget and len(res.history) == budget

    err_hist = res.history - f.f_star
    err = float(res.best_f - f.f_star)
    half = budget // 2
    err_half = float(err_hist[half - 1])
    d_half = d_end = np.nan
    if log:
        for rec in log:
            if rec["n_evals"] >= half:
                d_half = rec["distance"]
                break
        d_end = log[-1]["distance"]
    gains = (err_hist[:-1] - err_hist[1:]) > 1e-8 * np.maximum(1.0, np.abs(res.history[:-1]))
    t_last = float((np.flatnonzero(gains)[-1] + 2) / budget) if gains.any() else 0.0

    xs = f.x_star
    bx = res.best_x
    lam = np.nan
    if np.dot(xs, xs) > 0:   # fraction du chemin x* -> 0 parcourue par best_x
        lam = float(np.dot(bx - xs, -xs) / np.dot(xs, xs))
    z1 = float(bx[0] - xs[0] + (1.0 if fn == "rosenbrock" else 0.0))

    # Diagnostics POST HOC (ajoutés après une première lecture des résultats,
    # purement descriptifs, sans effet sur les tests) :
    # - coordonnée « piégée en 0 » : |best_x_j| < 1e-3 (ub - lb) alors que
    #   |x*_j| > 1e-2 (ub - lb) (l'optimum n'est pas lui-même près de 0) ;
    # - coordonnée « au bord » : best_x_j à moins de 1e-9 (ub - lb) d'une borne.
    width = f.ub - f.lb
    n_trap = int(np.sum((np.abs(bx) < 1e-3 * width) & (np.abs(xs) > 1e-2 * width)))
    n_bound = int(np.sum(np.minimum(bx - f.lb, f.ub - bx) < 1e-9 * width))

    fail = err > FAIL_THRESHOLD[fn]
    mode = "succès"
    if fail:
        if err_half > 0 and err >= STAG_RATIO * err_half:
            mode = ("convergence prématurée" if (np.isfinite(d_half) and d_half < COLLAPSE_DIST)
                    else "stagnation (diversité conservée)")
        else:
            mode = "progression lente"

    grid = np.unique(np.linspace(1, budget, N_CHECKPOINTS).astype(int))
    return {
        "algo": algo, "fonction": fn, "decale": shifted, "probleme": problem_label(fn, shifted),
        "graine": seed, "budget": budget, "n_evals": res.n_evals, "best_f": float(res.best_f),
        "erreur": err, "erreur_plancher": err if err >= ZERO_TOL else 0.0,
        "erreur_mi_budget": err_half, "echec": bool(fail), "mode": mode,
        "t_dernier_gain": t_last, "distance_mi_budget": d_half, "distance_fin": d_end,
        "dist_xstar": float(np.linalg.norm(bx - xs)), "dist_origine": float(np.linalg.norm(bx)),
        "norme_xstar": float(np.linalg.norm(xs)), "lambda_vers_origine": lam,
        "z1": z1, "n_coord_piegees_0": n_trap, "n_coord_au_bord": n_bound,
        "best_x": " ".join(f"{v:.6g}" for v in bx), "duree_s": dt,
        "_curve": (grid, err_hist[grid - 1].copy()),
    }


# --------------------------------------------------------------- analyses
def fmt(x: float) -> str:
    if not np.isfinite(x):
        return "nan"
    if x == 0:
        return "0"
    return f"{x:.3g}" if 1e-3 <= abs(x) < 1e4 else f"{x:.2e}"


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["probleme", "fonction", "decale", "algo"], sort=False)["erreur"]
    s = g.agg(mediane="median", q25=lambda v: v.quantile(0.25), q75=lambda v: v.quantile(0.75),
              minimum="min", maximum="max", moyenne="mean").reset_index()
    s["n_echecs"] = df.groupby(["probleme", "fonction", "decale", "algo"], sort=False)["echec"].sum().values
    s["n_runs"] = df.groupby(["probleme", "fonction", "decale", "algo"], sort=False)["echec"].size().values
    return s


def run_stats(df: pd.DataFrame, problems: list[str]) -> tuple[StatLedger, pd.DataFrame, pd.DataFrame]:
    led = StatLedger(alpha=ALPHA)
    fr_rows = []
    piv = {p: df[df.probleme == p].pivot(index="graine", columns="algo", values="erreur_plancher")
           for p in problems}
    for group, algos in (("principal", MAIN), ("ablation", ABLATION)):
        for p in problems:
            fr = friedman(piv[p][algos].to_numpy())
            led.add("friedman", f"{p}|{group}", f"Friedman {group} ({', '.join(algos)})", fr["p"],
                    probleme=p, groupe=group, stat=fr["stat"])
            fr_rows.append({"probleme": p, "groupe": group, "stat": fr["stat"], "p": fr["p"],
                            **{f"rang_moyen_{a}": r for a, r in zip(algos, fr["mean_ranks"])}})
        # Friedman sur les problèmes (Demšar 2006) : blocs = problèmes, valeur = médiane.
        med = np.array([[piv[p][a].median() for a in algos] for p in problems])
        fr = friedman(med)
        led.add("friedman", f"global|{group}", f"Friedman {group} sur les {len(problems)} problèmes",
                fr["p"], probleme="(tous)", groupe=group, stat=fr["stat"])
        fr_rows.append({"probleme": "(tous, médianes)", "groupe": group, "stat": fr["stat"], "p": fr["p"],
                        **{f"rang_moyen_{a}": r for a, r in zip(algos, fr["mean_ranks"])}})
    pairs = [(a, b, "principal", "") for a, b in itertools.combinations(MAIN, 2)]
    pairs += [(a, b, "ablation", why) for a, b, why in ABLATION_CONTRASTS]
    for p in problems:
        for a, b, group, why in pairs:
            w = wilcoxon_paired(piv[p][a].to_numpy(), piv[p][b].to_numpy())
            led.add("wilcoxon", f"{p}|{group}", f"{a} vs {b}", w["p"], probleme=p, groupe=group,
                    a=a, b=b, contraste=why, stat=w["stat"], n_nonzero=w["n_nonzero"],
                    rang_biserial=w["rank_biserial"], mediane_diff=w["median_diff"],
                    frac_a_meilleur=w["frac_a_better"])
    tab = led.table()
    return led, tab, pd.DataFrame(fr_rows)


def failures_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (p, a), g in df.groupby(["probleme", "algo"], sort=False):
        fail = g[g.echec]
        modes = fail["mode"].value_counts().to_dict()
        rows.append({
            "probleme": p, "algo": a, "n_echecs": int(len(fail)), "n_runs": int(len(g)),
            "graines_en_echec": " ".join(str(s) for s in sorted(fail.graine)),
            "n_stagnation_prematuree": modes.get("convergence prématurée", 0),
            "n_stagnation_diversite": modes.get("stagnation (diversité conservée)", 0),
            "n_progression_lente": modes.get("progression lente", 0),
            "erreur_mediane_echecs": float(fail.erreur.median()) if len(fail) else np.nan,
            "erreur_max": float(g.erreur.max()),
            "distance_mi_budget_mediane_echecs": float(fail.distance_mi_budget.median()) if len(fail) else np.nan,
            "echecs_avec_coord_piegee_0": int((fail.n_coord_piegees_0 > 0).sum()),
            "echecs_avec_coord_au_bord": int((fail.n_coord_au_bord > 0).sum()),
        })
    return pd.DataFrame(rows)


def bias_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (fn, a), g in df.groupby(["fonction", "algo"], sort=False):
        u, s = g[~g.decale], g[g.decale]
        rows.append({
            "fonction": fn, "algo": a,
            "mediane_nondec": float(u.erreur.median()), "mediane_dec": float(s.erreur.median()),
            "echecs_nondec": int(u.echec.sum()), "echecs_dec": int(s.echec.sum()),
            "lambda_median_dec": float(s.lambda_vers_origine.median()),
            "lambda_median_dec_echecs": float(s[s.echec].lambda_vers_origine.median()) if s.echec.any() else np.nan,
            "lambda_median_nondec": float(u.lambda_vers_origine.median()),
            "dist_origine_rel_dec": float((s.dist_origine / s.norme_xstar).median()),
            "runs_dec_coord_piegee_0": int((s.n_coord_piegees_0 > 0).sum()),
            "runs_nondec_coord_piegee_0": int((u.n_coord_piegees_0 > 0).sum()),
        })
    return pd.DataFrame(rows)


def shifts_table(seeds: list[int]) -> pd.DataFrame:
    """Vecteurs de décalage de la campagne, recalculés depuis benchmarks.py (aucun run)."""
    rows = []
    for fn in FUNCTIONS:
        lb, ub = DOMAINS[fn]
        hw = (ub - lb) / 2.0
        for s in seeds:
            o = shift_vector(fn, DIM, s)
            r = {"fonction": fn, "graine": s}
            r.update({f"o_{j}": float(v) for j, v in enumerate(o)})
            r.update({"demi_largeur": hw, "norme_o": float(np.linalg.norm(o)),
                      "norme_o_pct_norme_demi_largeur": float(np.linalg.norm(o) / (hw * np.sqrt(DIM)) * 100),
                      "max_abs_o_pct_demi_largeur": float(np.abs(o).max() / hw * 100),
                      "min_abs_o_pct_demi_largeur": float(np.abs(o).min() / hw * 100)})
            rows.append(r)
    return pd.DataFrame(rows)


def dominant_coord_table(df: pd.DataFrame) -> pd.DataFrame:
    """POST HOC, descriptif (aucun run) : sur sphere décalée, coordonnée qui porte le plus d'erreur.

    Pour chaque run : j* = argmax_j |x_j − o_j| ; part de l'erreur portée par j* ;
    |o_j*| et min_j |o_j| en % de la demi-largeur ; frac_vers_0 = (o_j* − x_j*) / o_j*
    (0 : sur l'optimum, 1 : en 0, entre les deux : entre o_j* et 0).
    """
    rows = []
    hw = (DOMAINS["sphere"][1] - DOMAINS["sphere"][0]) / 2.0
    for _, r in df[df.probleme == problem_label("sphere", True)].iterrows():
        o = shift_vector("sphere", DIM, int(r.graine))
        x = np.array([float(t) for t in r.best_x.split()])
        res = (x - o) ** 2
        j = int(np.argmax(res))
        rows.append({"algo": r.algo, "graine": int(r.graine), "erreur": r.erreur,
                     "min_abs_o_pct": float(np.abs(o).min() / hw * 100),
                     "j_dominant": j, "o_j": float(o[j]), "x_j": float(x[j]),
                     "abs_o_j_pct": float(abs(o[j]) / hw * 100),
                     "part_erreur_j": float(res[j] / res.sum()) if res.sum() > 0 else np.nan,
                     "frac_vers_0": float((o[j] - x[j]) / o[j])})
    return pd.DataFrame(rows)


def main_comparisons(df: pd.DataFrame, problems: list[str]) -> pd.DataFrame:
    """40 Wilcoxon appariés (Pratt) de la famille principale, Holm sur ces 40."""
    rows = []
    for a, b in MAIN_COMPARISONS:
        for p in problems:
            piv = df[df.probleme == p].pivot(index="graine", columns="algo", values="erreur_plancher")
            A, B = piv[a].to_numpy(), piv[b].to_numpy()
            w = wilcoxon_paired(A, B)
            r = w["rank_biserial"]
            rows.append({
                "a": a, "b": b, "probleme": p, "n": w["n"], "p": w["p"],
                "rang_biserial": r,
                "favorise_par_r": a if r < 0 else (b if r > 0 else "aucun"),
                "mediane_a": float(np.median(A)), "mediane_b": float(np.median(B)),
                "mediane_diff_a_moins_b": w["median_diff"],
                "graines_a_gagne": int((A < B).sum()), "graines_b_gagne": int((A > B).sum()),
                "graines_egalite": int((A == B).sum()),
            })
    out = pd.DataFrame(rows)
    out["p_holm40"] = holm(out.p.to_numpy())
    out["sig_holm40"] = out.p_holm40 < ALPHA
    out["conclusion"] = [
        (f"{fav} meilleur" if sig else "pas de différence démontrée")
        for fav, sig in zip(out.favorise_par_r, out.sig_holm40)]
    return out


def curve_quantiles(results: list[dict]) -> pd.DataFrame:
    by = {}
    for r in results:
        grid, c = r["_curve"]
        by.setdefault((r["algo"], r["probleme"]), (grid, []))[1].append(c)
    rows = []
    for (a, p), (grid, cs) in by.items():
        C = np.vstack(cs)
        q = np.quantile(C, [0.25, 0.5, 0.75], axis=0)
        for i, e in enumerate(grid):
            rows.append({"algo": a, "probleme": p, "evaluations": int(e),
                         "q25": q[0, i], "mediane": q[1, i], "q75": q[2, i]})
    return pd.DataFrame(rows)


def plot_convergence(cq: pd.DataFrame, algos: list[str], shifted: bool, path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, len(FUNCTIONS), figsize=(4.2 * len(FUNCTIONS), 3.8))
    for ax, fn in zip(axes, FUNCTIONS):
        p = problem_label(fn, shifted)
        for a in algos:
            d = cq[(cq.algo == a) & (cq.probleme == p)]
            fl = lambda v: np.maximum(v, ZERO_TOL)  # noqa: E731
            ax.plot(d.evaluations, fl(d.mediane), color=COLORS[a], label=a, lw=1.6)
            ax.fill_between(d.evaluations, fl(d.q25), fl(d.q75), color=COLORS[a], alpha=0.18, lw=0)
        ax.set_yscale("log")
        ax.set_title(f"{fn} ({'décalée' if shifted else 'non décalée'})", fontsize=10)
        ax.set_xlabel("évaluations")
        ax.axhline(ZERO_TOL, color="k", lw=0.6, ls=":")
        ax.grid(alpha=0.3, which="major")
    axes[0].set_ylabel("erreur f - f* (plancher 1e-8)")
    axes[0].legend(fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_per_seed(df: pd.DataFrame, fn: str, path: Path) -> None:
    algos = list(ALGOS)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    for ax, sh in zip(axes, (False, True)):
        d = df[(df.fonction == fn) & (df.decale == sh)]
        for i, a in enumerate(algos):
            v = d[d.algo == a].sort_values("graine")
            x = i + (v.graine.to_numpy() - 14.5) / 40
            y = np.maximum(v.erreur.to_numpy(), 1e-12)
            ax.scatter(x, y, s=12, color=COLORS[a], edgecolor=np.where(v.echec, "k", "none"))
        ax.axhline(FAIL_THRESHOLD[fn], color="k", ls="--", lw=0.8, label=f"seuil d'échec {FAIL_THRESHOLD[fn]:g}")
        ax.set_yscale("log")
        ax.set_xticks(range(len(algos)), algos, rotation=20, fontsize=8)
        ax.set_title(f"{fn} {'décalée' if sh else 'non décalée'} : erreur finale par graine", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("erreur finale (plancher 1e-12)")
    fig.suptitle("SYNTHÉTIQUE (fonction de test) - chaque point = une graine, contour noir = échec", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------ NOTES
MARKER = "<!-- ANALYSE MANUELLE : tout ce qui suit ce marqueur est conservé lors d'une régénération -->"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt(v) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def write_notes(out: Path, df, summ, tab, fr, fails, bias, led, budget, seeds, durations, quick, comps,
                shifts) -> None:
    old = (out / "NOTES.md").read_text(encoding="utf-8") if (out / "NOTES.md").exists() else ""
    manual = old.split(MARKER, 1)[1] if MARKER in old else "\n\n(analyse à rédiger après lecture des résultats)\n"
    L = []
    L.append("# Phase 1 – Optimisation : GWO, multi-meutes, PSO, recherche aléatoire\n")
    L.append("**SYNTHÉTIQUE** : fonctions de test mathématiques. Ces résultats ne disent rien de vrais loups ; "
             "la hiérarchie alpha/beta/delta est une abstraction algorithmique (Mech 1999).\n")
    L.append("*Section générée automatiquement par `experiments/run_optim.py` à partir des CSV ; "
             "ne pas la modifier à la main.*\n")
    if quick:
        L.append("> **MODE --quick** : 3 graines et petit budget, uniquement pour vérifier que tout tourne. "
                 "Aucune conclusion à en tirer.\n")
    L.append("## Protocole (fixé avant l'exécution de la campagne)\n")
    L.append(f"- Dimension D = {DIM}, budget = {budget} évaluations par run, identique pour tous les algorithmes "
             f"(CEC 2005 : 10 000 x D ; Suganthan et al. 2005). Graines : {len(seeds)} ({seeds[0]}..{seeds[-1]}), "
             "aléa par `np.random.default_rng(seed)` uniquement.")
    L.append("- 5 fonctions (sphere, rosenbrock, rastrigin, ackley, griewank ; domaines de Mirjalili 2014) en "
             "versions non décalée et décalée = 10 problèmes. Décalage : optimum o ~ U(0.8 lb, 0.8 ub), tiré par "
             "`default_rng((graine, 20190, indice_fonction))`, flux distinct de celui des algorithmes, identique "
             "pour tous les algorithmes à graine égale, différent d'une graine à l'autre.")
    L.append("- Rosenbrock non décalée : optimum en (1,…,1), pas en 0 (rosen(0) = D - 1 = 9). Le biais vers "
             "l'origine y est mesuré par la position finale (λ ci-dessous), pas seulement par le score.")
    L.append("- Algorithmes (paramètres de la littérature, non réglés) : GWO (Mirjalili 2014, 30 loups, a linéaire "
             "2 → 0) ; GWO-10 (meute de 10) ; MP-3x10 (3 meutes de 10, migration en anneau de 10 % toutes les "
             "10 itérations) ; MP-3x10-sansmig (mêmes meutes, sans migration) ; PSO à constriction "
             "(Clerc & Kennedy 2002, χ = 0.72984, c1 = c2 = 2.05, 30 particules, gbest) ; RS (recherche aléatoire).")
    L.append("- Erreur = f(best_x) − f*. Pour les tests et les rangs, une erreur < 1e-8 vaut 0 (CEC 2005).")
    L.append("- **Seuil d'échec** (fixé avant les résultats) : erreur finale > 1e-6 pour sphere, > 1e-2 pour "
             "rosenbrock, rastrigin, ackley, griewank. Justification : niveaux de précision fixés de CEC 2005 "
             "(1e-6 pour les fonctions unimodales F1-F5, 1e-2 pour F6-F25, dont Rosenbrock décalée F6) ; ils "
             "sont externes à cette étude, donc non choisis au vu des résultats.")
    L.append("- **Modes d'échec** (règle fixée avant les résultats) : *stagnation* si l'erreur finale est ≥ 0.9 × "
             "l'erreur à mi-budget ; c'est une *convergence prématurée* si de plus la distance normalisée de la "
             "population à son guide est < 1e-3 à mi-budget (population déjà effondrée), sinon *stagnation "
             "(diversité conservée)* ; *progression lente* sinon (encore > 10 % de gain sur la 2e moitié). Pour les "
             "variantes GWO, « progression lente » ne signifie PAS « budget insuffisant » : a(t) est indexé sur le "
             "budget, la descente finale est programmée par a → 0.")
    L.append("- Statistiques : Friedman (blocs = graines) par problème pour le groupe principal "
             f"({', '.join(MAIN)}) et pour l'ablation ({', '.join(ABLATION)}), plus un Friedman sur les 10 "
             "problèmes (blocs = problèmes, valeur = médiane, Demšar 2006) par groupe ; Wilcoxon signé apparié "
             "par graine (zero_method = Pratt) sur les 6 paires du groupe principal et les 3 contrastes de "
             "l'ablation ; taille d'effet = corrélation rang-bisériale appariée (Kerby 2014 ; r < 0 : le "
             "premier algorithme a les plus petites erreurs). Holm local (par problème et par groupe) et Holm "
             f"**global sur tous les tests de la campagne**, α = {ALPHA}.\n")

    L.append("## Durées mesurées\n")
    if durations is not None:
        L.append(f"- Campagne : {durations['total']:.1f} s de temps réel ({durations['workers']} processus), "
                 f"{len(df)} runs, durée médiane d'un run {df.duree_s.median():.2f} s "
                 f"(max {df.duree_s.max():.2f} s).\n")
    else:
        L.append(f"- Ce fichier a été régénéré par `--reanalyse` depuis `runs_par_graine.csv` (aucun nouveau run). "
                 f"{len(df)} runs ; somme des durées des runs {df.duree_s.sum():.0f} s, durée médiane d'un run "
                 f"{df.duree_s.median():.2f} s (max {df.duree_s.max():.2f} s). La durée murale de la campagne "
                 "n'est pas stockée dans les CSV (voir l'analyse manuelle).\n")

    L.append("## Erreur finale : médiane [q25 ; q75] et échecs sur " f"{len(seeds)} graines\n")
    s = summ.copy()
    s["médiane [q25 ; q75]"] = [f"{fmt(m)} [{fmt(a)} ; {fmt(b)}]" for m, a, b in zip(s.mediane, s.q25, s.q75)]
    s["min / max"] = [f"{fmt(a)} / {fmt(b)}" for a, b in zip(s.minimum, s.maximum)]
    s["échecs"] = [f"{int(n)}/{int(t)}" for n, t in zip(s.n_echecs, s.n_runs)]
    L.append(md_table(s[["probleme", "algo", "médiane [q25 ; q75]", "min / max", "échecs"]]) + "\n")

    L.append("## Échecs par graine\n")
    L.append("Colonnes *post hoc* (définies après une première lecture des résultats, descriptives, sans "
             "effet sur les tests) : « coord. piégée en 0 » = au moins une coordonnée de best_x avec "
             "|x_j| < 1e-3 (ub − lb) alors que |x*_j| > 1e-2 (ub − lb) ; « coord. au bord » = au moins une "
             "coordonnée à moins de 1e-9 (ub − lb) d'une borne.\n")
    f2 = fails.copy()
    f2["graines_en_echec"] = [("toutes" if n == t and n > 0 else g or "-")
                              for n, t, g in zip(f2.n_echecs, f2.n_runs, f2.graines_en_echec)]
    f2 = f2[["probleme", "algo", "n_echecs", "graines_en_echec", "n_stagnation_prematuree",
             "n_stagnation_diversite", "n_progression_lente", "erreur_mediane_echecs",
             "echecs_avec_coord_piegee_0", "echecs_avec_coord_au_bord"]]
    f2.columns = ["problème", "algo", "échecs", "graines en échec", "conv. prématurée",
                  "stagnation (div.)", "progression lente", "erreur médiane des échecs",
                  "dont coord. piégée en 0 (post hoc)", "dont coord. au bord (post hoc)"]
    L.append(md_table(f2) + "\n")

    L.append("## Comparaisons principales (40 Wilcoxon, Holm sur 40)\n")
    L.append("**Honnêteté sur le statut de cette famille** : ces 4 comparaisons × 10 problèmes figuraient au plan "
             "initial, mais la famille de 40 tests a été DÉSIGNÉE comme principale APRÈS avoir vu les résultats de "
             "la campagne (à la demande de la relecture). Ce n'est donc pas un plan pré-enregistré. Wilcoxon signé "
             "apparié par graine (Pratt) sur l'erreur avec plancher 1e-8 ; Holm sur ces 40 tests seulement. "
             "Sens de la taille d'effet : r = rang-bisériale de d = erreur(a) − erreur(b) ; **r < 0 : a meilleur**, "
             "r > 0 : b meilleur. Fichier : `comparaisons_principales.csv`.\n")
    c = comps.copy()
    c["comparaison"] = c.a + " vs " + c.b
    c["graines a / b / égal"] = [f"{x} / {y} / {z}" for x, y, z in
                                 zip(c.graines_a_gagne, c.graines_b_gagne, c.graines_egalite)]
    L.append(md_table(c[["comparaison", "probleme", "p", "p_holm40", "rang_biserial", "mediane_diff_a_moins_b",
                         "graines a / b / égal", "conclusion"]]) + "\n")
    L.append(f"- Significatifs après Holm(40) : {int(c.sig_holm40.sum())} sur 40.\n")

    L.append("## Tests statistiques EXPLORATOIRES (112 tests)\n")
    L.append("Tout ce qui suit (Friedman, comparaisons contre RS, autres paires, Holm local et global sur 112) est "
             "**exploratoire** : à lire comme une description, pas comme une confirmation.\n")
    n_w = int((tab.kind == "wilcoxon").sum())
    n_f = int((tab.kind == "friedman").sum())
    L.append(f"- **Nombre total de tests réalisés : {led.n_tests}** ({n_f} Friedman + {n_w} Wilcoxon).")
    L.append(f"- Significatifs à α = {ALPHA} : {int(tab.sig_brut.sum())} sans correction, "
             f"{int(tab.sig_local.sum())} après Holm local, **{int(tab.sig_global.sum())} après Holm global**.")
    surv = tab[tab.sig_global]
    vs_rs = surv[(surv.kind == "wilcoxon") & ((surv.a == "RS") | (surv.b == "RS"))]
    fr_main = surv[(surv.kind == "friedman") & (surv.groupe == "principal")]
    informative = surv[(surv.kind == "wilcoxon") & (surv.a != "RS") & (surv.b != "RS")]
    L.append(f"- Parmi les {len(surv)} tests qui survivent à Holm global : {len(vs_rs)} Wilcoxon opposent un "
             f"algorithme à RS (triviaux) et {len(fr_main)} Friedman du groupe principal, qui contient RS et en est "
             f"largement porté ; restent {len(informative)} Wilcoxon informatifs "
             f"({int((informative.groupe == 'principal').sum())} PSO contre GWO ou MP-3x10, "
             f"{int((informative.groupe == 'ablation').sum())} de l'ablation) et "
             f"{len(surv) - len(vs_rs) - len(fr_main) - len(informative)} Friedman d'ablation.")
    lost = tab[tab.perdu_par_correction_globale]
    L.append(f"- Tests significatifs après Holm local mais PLUS après Holm global : {len(lost)}.")
    if len(lost):
        L.append("\n" + md_table(lost[["probleme", "groupe", "label", "p", "p_holm_local", "p_holm_global"]]) + "\n")
    L.append("\n### Friedman\n")
    L.append(md_table(fr) + "\n")
    L.append("### Wilcoxon (p brute, Holm global, taille d'effet)\n")
    w = tab[tab.kind == "wilcoxon"][["probleme", "groupe", "label", "p", "p_holm_global", "sig_global",
                                     "rang_biserial", "frac_a_meilleur"]]
    L.append(md_table(w) + "\n")

    L.append("## Ablation du multi-meutes\n")
    for a, b, why in ABLATION_CONTRASTS:
        sub = tab[(tab.kind == "wilcoxon") & (tab.a == a) & (tab.b == b)]
        better = sub[sub.sig_global & (sub.rang_biserial < 0)].probleme.tolist()
        worse = sub[sub.sig_global & (sub.rang_biserial > 0)].probleme.tolist()
        L.append(f"- **{a} vs {b}** ({why}) : {a} significativement meilleur (Holm global) sur "
                 f"{len(better)} problème(s) {better} ; significativement pire sur {len(worse)} {worse} ; "
                 f"non significatif sur {len(sub) - len(better) - len(worse)}.")
    L.append("")

    L.append("## Amplitude des décalages de la campagne (`shifts.csv`)\n")
    L.append("Recalculés depuis `benchmarks.py` (aucun run). Pour chaque (fonction, graine) : norme ‖o‖₂ en % de la "
             "norme du vecteur des demi-largeurs (√D × demi-largeur), et max_j |o_j| en % de la demi-largeur. "
             "Rappel : o_j ~ U(−0,8 h, 0,8 h), donc ‖o‖ / ‖h‖ ≈ 0,8 / √3 ≈ 46 % en moyenne. Dans le diagnostic "
             "`diagnostic_decalage/`, toutes les coordonnées ont |o_j| = niveau × h : la norme ET le max valent "
             f"exactement le niveau ({', '.join(f'{int(round(v * 100))} %' for v in DIAG_LEVELS)}).\n")
    rows = []
    for fn, g in shifts.groupby("fonction", sort=False):
        for col, lab in (("norme_o_pct_norme_demi_largeur", "‖o‖ / ‖h‖ (%)"),
                         ("max_abs_o_pct_demi_largeur", "max |o_j| / h (%)"),
                         ("min_abs_o_pct_demi_largeur", "min |o_j| / h (%)")):
            v = g[col]
            rows.append({"fonction": fn, "mesure": lab, "médiane": round(v.median(), 1),
                         "q25": round(v.quantile(0.25), 1), "q75": round(v.quantile(0.75), 1),
                         "min": round(v.min(), 1), "max": round(v.max(), 1)})
    L.append(md_table(pd.DataFrame(rows)) + "\n")

    L.append("## Biais vers l'origine (Niu et al. 2019)\n")
    L.append("λ = <best_x − x*, −x*> / ||x*||² : fraction du segment x* → 0 parcourue par la solution finale "
             "(0 : sur l'optimum ; > 0 : du côté de l'origine ; non défini si x* = 0). À comparer à la ligne RS "
             "(recherche aléatoire, sans dynamique) : le domaine étant centré sur 0, λ > 0 est attendu même sans "
             "biais. Sur Rosenbrock, λ reflète surtout la vallée x_(j+1) ≈ x_j². Comparaison descriptive, post hoc "
             "(pas de test supplémentaire).\n")
    L.append(md_table(bias) + "\n")
    L.append(MARKER + manual)
    (out / "NOTES.md").write_text("\n".join(L), encoding="utf-8")


# ------------------------------------------------------ diagnostic décalage
def diag_shift(level: float, seed: int, half_width: float) -> np.ndarray:
    """o = signe_j x niveau x demi-largeur ; signes tirés par graine, flux dédié,
    identiques pour GWO et PSO et pour tous les niveaux."""
    signs = np.random.default_rng((int(seed), DIAG_STREAM)).choice([-1.0, 1.0], size=DIM)
    return signs * level * half_width


def diag_one(task: tuple) -> dict:
    algo, level, seed, budget = task
    opt, kw = ALGOS[algo]
    lb, ub = -100.0, 100.0                         # domaine de sphere de la campagne
    o = diag_shift(level, seed, (ub - lb) / 2)
    f = Benchmark(name="sphere", dim=DIM, shifted=level > 0, lb=lb, ub=ub, x_star=o, f_star=0.0)
    t0 = time.perf_counter()
    res = opt(f, DIM, lb, ub, budget, seed, **kw)
    assert res.n_evals == budget
    err = float(res.best_f)
    return {"algo": algo, "niveau_decalage": level, "norme_o": float(np.linalg.norm(o)), "graine": seed,
            "budget": budget, "erreur": err, "erreur_plancher": err if err >= ZERO_TOL else 0.0,
            "echec": bool(err > FAIL_THRESHOLD["sphere"]),
            "erreur_mi_budget": float(res.history[budget // 2 - 1]),
            "best_x": " ".join(f"{v:.6g}" for v in res.best_x), "duree_s": time.perf_counter() - t0}


def run_diagnostic(quick: bool, workers: int) -> None:
    seeds = QUICK_SEEDS if quick else SEEDS
    budget = QUICK_BUDGET if quick else BUDGET
    out = ROOT / "results" / "optim" / ("quick" if quick else "") / "diagnostic_decalage"
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(a, lv, s, budget) for a in DIAG_ALGOS for lv in DIAG_LEVELS for s in seeds]
    print(f"DIAGNOSTIC (exploratoire) : {len(tasks)} runs, sphere D = {DIM}, budget = {budget}, "
          f"niveaux {DIAG_LEVELS}, {workers} processus", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(diag_one, tasks, chunksize=2))
    total = time.perf_counter() - t0
    df = pd.DataFrame(rows)
    df.to_csv(out / "runs.csv", index=False)

    g = df.groupby(["niveau_decalage", "algo"])
    syn = g.erreur.agg(mediane="median", q25=lambda v: v.quantile(0.25), q75=lambda v: v.quantile(0.75),
                       minimum="min", maximum="max").reset_index()
    syn["n_echecs"] = g.echec.sum().values
    syn["n_runs"] = g.echec.size().values
    syn.to_csv(out / "synthese.csv", index=False)

    wrows = []
    for lv in DIAG_LEVELS:
        piv = df[df.niveau_decalage == lv].pivot(index="graine", columns="algo", values="erreur_plancher")
        A, B = piv["GWO"].to_numpy(), piv["PSO"].to_numpy()
        w = wilcoxon_paired(A, B)
        wrows.append({"niveau_decalage": lv, "p": w["p"], "rang_biserial_GWO_moins_PSO": w["rank_biserial"],
                      "graines_GWO_gagne": int((A < B).sum()), "graines_PSO_gagne": int((A > B).sum()),
                      "graines_egalite": int((A == B).sum())})
    wt = pd.DataFrame(wrows)
    wt["p_holm_niveaux"] = holm(wt.p.to_numpy())
    wt.to_csv(out / "wilcoxon.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for a in DIAG_ALGOS:
        d = syn[syn.algo == a]
        x = d.niveau_decalage * 100
        fl = lambda v: np.maximum(v, ZERO_TOL)  # noqa: E731
        ax.plot(x, fl(d.mediane), "o-", color=COLORS[a], label=f"{a} (médiane)")
        ax.fill_between(x, fl(d.q25), fl(d.q75), color=COLORS[a], alpha=0.2, lw=0)
        pts = df[df.algo == a]
        jitter = (pts.graine - 14.5) / 30 * (1 if a == "GWO" else -1)
        ax.scatter(pts.niveau_decalage * 100 + jitter, fl(pts.erreur), s=6, color=COLORS[a], alpha=0.5)
    ax.axhline(FAIL_THRESHOLD["sphere"], color="k", ls="--", lw=0.8, label="seuil d'échec 1e-6")
    ax.set_yscale("log")
    ax.set_xlabel("décalage |o_j| en % de la demi-largeur du domaine")
    ax.set_ylabel("erreur finale (plancher 1e-8)")
    ax.set_title(f"SYNTHÉTIQUE, EXPLORATOIRE - sphere D={DIM}, budget={budget}, {len(seeds)} graines", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "erreur_vs_decalage.png", dpi=120)
    plt.close(fig)

    L = ["# Diagnostic du décalage (EXPLORATOIRE)\n",
         "**SYNTHÉTIQUE** (fonction de test) et **EXPLORATOIRE** : diagnostic ajouté après la campagne, "
         "à la demande de la relecture, pour voir comment l'erreur du GWO évolue quand l'optimum s'éloigne de 0. "
         "Aucun lien avec de vrais loups.\n",
         *(["> **MODE --quick : aucune conclusion.** 3 graines et budget de 3000, uniquement pour vérifier que "
            "le diagnostic tourne.\n"] if quick else []),
         "## Protocole\n",
         f"- sphere, D = {DIM}, domaine [-100, 100]^D (celui de la campagne), budget {budget}, "
         f"{len(seeds)} graines, GWO (1 meute de 30) et PSO (constriction, gbest), paramètres de la campagne.",
         f"- Optimum o avec |o_j| = niveau × 100 pour TOUTES les coordonnées, niveaux "
         f"{', '.join(f'{int(round(v * 100))}' for v in DIAG_LEVELS)} % ; "
         f"signes tirés par `default_rng((graine, {DIAG_STREAM}))`, flux distinct de celui des algorithmes, "
         "identiques pour GWO et PSO et pour tous les niveaux à graine égale (seule l'amplitude varie). Choix : "
         "toutes les coordonnées au même |o_j| pour que le niveau soit la seule variable.",
         "- Échec : erreur > 1e-6 (seuil sphere de la campagne, CEC 2005). Wilcoxon apparié GWO vs PSO par niveau "
         f"(Pratt, erreur avec plancher 1e-8), Holm sur ces {len(DIAG_LEVELS)} tests (exploratoire) ; r < 0 : GWO "
         "meilleur.",
         "- Comparaison avec la campagne : dans la campagne, o_j ~ U(−0,8 h, 0,8 h) indépendamment par coordonnée "
         "(voir `../shifts.csv` et la section « Amplitude des décalages » de `../NOTES.md`) ; ici toutes les "
         "coordonnées ont la même amplitude. Ce diagnostic ne contient donc jamais de coordonnée dont l'optimum "
         "est proche de 0 sans y être.",
         f"- Durée : {total:.1f} s de temps réel ({workers} processus), {len(df)} runs.\n",
         "## Erreur finale\n"]
    sy = syn.copy()
    sy["médiane [q25 ; q75]"] = [f"{fmt(m)} [{fmt(a)} ; {fmt(b)}]" for m, a, b in zip(sy.mediane, sy.q25, sy.q75)]
    sy["min / max"] = [f"{fmt(a)} / {fmt(b)}" for a, b in zip(sy.minimum, sy.maximum)]
    sy["échecs"] = [f"{int(n)}/{int(t)}" for n, t in zip(sy.n_echecs, sy.n_runs)]
    L.append(md_table(sy[["niveau_decalage", "algo", "médiane [q25 ; q75]", "min / max", "échecs"]]) + "\n")
    L.append("## Wilcoxon GWO vs PSO par niveau (exploratoire)\n")
    L.append(md_table(wt) + "\n")
    L.append("Figure : `erreur_vs_decalage.png`.\n")
    (out / "NOTES.md").write_text("\n".join(L), encoding="utf-8")
    print(f"Diagnostic terminé en {total:.1f} s. Sorties dans {out}")


# ------------------------------------------------------------- analyse
def analyse_and_write(out: Path, df: pd.DataFrame, cq: pd.DataFrame, budget: int, seeds: list[int],
                      durations: dict | None, quick: bool) -> tuple:
    problems = [problem_label(fn, sh) for sh in (False, True) for fn in FUNCTIONS]
    summ = summarize(df)
    led, tab, fr = run_stats(df, problems)
    fails = failures_table(df)
    bias = bias_table(df)
    comps = main_comparisons(df, problems)
    shifts = shifts_table(seeds)
    shifts.to_csv(out / "shifts.csv", index=False)
    dominant_coord_table(df).to_csv(out / "sphere_dec_coordonnee_dominante.csv", index=False)

    summ.to_csv(out / "synthese.csv", index=False)
    tab.to_csv(out / "tests_statistiques.csv", index=False)
    fr.to_csv(out / "friedman.csv", index=False)
    fails.to_csv(out / "echecs_par_graine.csv", index=False)
    bias.to_csv(out / "biais_origine.csv", index=False)
    comps.to_csv(out / "comparaisons_principales.csv", index=False)

    tag = "SYNTHÉTIQUE (fonctions de test)"
    for sh in (False, True):
        sfx = "decale" if sh else "non_decale"
        plot_convergence(cq, MAIN, sh, out / f"convergence_{sfx}.png",
                         f"{tag} - D={DIM}, budget={budget}, {len(seeds)} graines : médiane et quartiles")
        plot_convergence(cq, ABLATION, sh, out / f"convergence_ablation_{sfx}.png",
                         f"{tag} - ablation multi-meutes, D={DIM}, budget={budget}, {len(seeds)} graines")
    for fn in FUNCTIONS:
        plot_per_seed(df, fn, out / f"par_graine_{fn}.png")
    write_notes(out, df, summ, tab, fr, fails, bias, led, budget, seeds, durations, quick, comps, shifts)
    return led, tab, comps


# -------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="3 graines, budget 3000 (vérification)")
    ap.add_argument("--reanalyse", action="store_true",
                    help="recalcule tout depuis runs_par_graine.csv et convergence_quantiles.csv, sans run")
    ap.add_argument("--diagnostic", action="store_true",
                    help="diagnostic exploratoire du décalage (sphere, GWO vs PSO)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()

    if args.diagnostic:
        run_diagnostic(args.quick, args.workers)
        return

    seeds = QUICK_SEEDS if args.quick else SEEDS
    budget = QUICK_BUDGET if args.quick else BUDGET
    out = ROOT / "results" / "optim" / ("quick" if args.quick else "")
    out.mkdir(parents=True, exist_ok=True)

    if args.reanalyse:
        df = pd.read_csv(out / "runs_par_graine.csv")
        cq = pd.read_csv(out / "convergence_quantiles.csv")
        assert set(df.graine) == set(seeds) and (df.n_evals == budget).all()
        led, tab, comps = analyse_and_write(out, df, cq, budget, seeds, None, args.quick)
        print(f"Réanalyse terminée (aucun run). Tests exploratoires : {led.n_tests} ; significatifs brut / Holm "
              f"local / Holm global : {int(tab.sig_brut.sum())} / {int(tab.sig_local.sum())} / "
              f"{int(tab.sig_global.sum())} ; comparaisons principales significatives (Holm 40) : "
              f"{int(comps.sig_holm40.sum())}/40")
        return

    tasks = [(a, fn, sh, s, budget) for a in ALGOS for fn in FUNCTIONS for sh in (False, True) for s in seeds]
    print(f"{len(tasks)} runs : {len(ALGOS)} algorithmes x {len(FUNCTIONS)} fonctions x 2 x {len(seeds)} graines, "
          f"D = {DIM}, budget = {budget}, {args.workers} processus", flush=True)
    t0 = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(run_one, tasks, chunksize=4), 1):
            results.append(r)
            if i % max(1, len(tasks) // 10) == 0:
                print(f"  {i}/{len(tasks)} runs ({time.perf_counter() - t0:.0f} s)", flush=True)
    total = time.perf_counter() - t0

    df = pd.DataFrame([{k: v for k, v in r.items() if k != "_curve"} for r in results])
    assert (df.n_evals == budget).all()
    problems = [problem_label(fn, sh) for sh in (False, True) for fn in FUNCTIONS]
    df["_p"] = df.probleme.map({p: i for i, p in enumerate(problems)})
    df["_a"] = df.algo.map({a: i for i, a in enumerate(ALGOS)})
    df = df.sort_values(["_p", "_a", "graine"]).drop(columns=["_p", "_a"]).reset_index(drop=True)
    cq = curve_quantiles(results)
    df.to_csv(out / "runs_par_graine.csv", index=False)
    cq.to_csv(out / "convergence_quantiles.csv", index=False)
    led, tab, comps = analyse_and_write(out, df, cq, budget, seeds,
                                        {"total": total, "workers": args.workers}, args.quick)
    print(f"Terminé en {total:.1f} s. Tests statistiques : {led.n_tests} ; "
          f"significatifs brut / Holm local / Holm global : {int(tab.sig_brut.sum())} / "
          f"{int(tab.sig_local.sum())} / {int(tab.sig_global.sum())}")
    print(f"Sorties dans {out}")


if __name__ == "__main__":
    main()
