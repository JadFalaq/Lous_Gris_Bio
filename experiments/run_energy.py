"""Application smart city : batterie de quartier sur 24 h (données SYNTHÉTIQUES).

Usage :
    .venv/bin/python -B experiments/run_energy.py --quick --workers 5   # graines 1000-1002, budget 2000
    .venv/bin/python -B experiments/run_energy.py --workers 5           # protocole du plan

Plan fixé avant exécution : results/energy/NOTES.md. Sorties : results/energy/
(complet) ou results/energy/quick/ (--quick, non confirmatoire).
Options de réduction (protocole réduit, à déclarer dans « Déviations ») :
--versions A et --n-scenarios N (N >= 10).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loupgris import energy as en  # noqa: E402
from loupgris.stats import holm, wilcoxon_paired  # noqa: E402

SYNTH = "SYNTHÉTIQUE"
ALGOS = list(en.ALGOS_STOCH) + ["regle_simple", "aucune_batterie"]
MAIN_FAMILY = [("GWO", "PSO", "A"), ("GWO", "PSO", "B"),
               ("GWO+controleur", "GWO", "A"), ("GWO+controleur", "GWO", "B")]


# ------------------------------------------------------------------ tâches
def ref_task(seed: int, versions: tuple[str, ...]) -> dict:
    t0 = time.perf_counter()
    sc = en.make_scenario(seed)
    lp = en.solve_lp(sc)
    out = {"seed": seed, "scenario": en.scenario_fingerprint(sc), "cloud": sc.cloud,
           "lp_cost": lp.cost, "lp_solver_obj": lp.solver_obj,
           "lp_simultane_max": lp.info["simultane_max"], "lp_g_simultane_max": lp.info["g_simultane_max"],
           "lp_violation": lp.info["violation"], "lp_realisable": bool(en.is_feasible(lp.p, sc)),
           "p_lp": lp.p}
    t_lp = time.perf_counter() - t0
    if "B" in versions:
        t1 = time.perf_counter()
        sq = en.solve_slsqp(sc, lp.p)
        out.update({"slsqp_cost": sq.cost, "slsqp_solver_obj": sq.solver_obj, "slsqp_start": sq.info["start"],
                    "slsqp_violation": sq.info["violation"], "slsqp_realisable": bool(en.is_feasible(sq.p, sc)),
                    "slsqp_n_success": sum(v["success"] for v in sq.info["per_start"].values()),
                    "slsqp_ecart_demarrages": (max(v["obj"] for v in sq.info["per_start"].values()) - sq.cost),
                    "p_slsqp": sq.p, "temps_slsqp_s": time.perf_counter() - t1})
    out["temps_lp_s"] = t_lp
    return out


def algo_task(args) -> dict:
    algo, version, seed, budget, shifted = args
    return en.run_algorithm(algo, version, seed, budget, shifted)


def deterministic_rows(seed: int, versions) -> list[dict]:
    sc = en.make_scenario(seed)
    rows = []
    for name, fn in (("regle_simple", en.simple_rule), ("aucune_batterie", en.no_battery)):
        p = fn(sc)
        for v in versions:
            rows.append({"algo": name, "version": v, "seed": seed, "ecriture": "centree", "budget": 0,
                         "n_evals": 0, "best_f": float(en.penalized(p, sc, v)),
                         "objectif": float(en.penalized(p, sc, v)), "cout": float(en.cost(p, sc, v)),
                         "violation": float(en.violation(p, sc)), "max_violation": float(en.max_violation(p, sc)),
                         "realisable": bool(en.is_feasible(p, sc)), "temps_s": 0.0,
                         "scenario": en.scenario_fingerprint(sc), "p": p})
    return rows


# ------------------------------------------------------------------ analyse
def q(x, k):
    return float(np.quantile(np.asarray(x, dtype=float), k))


def analyse(runs: pd.DataFrame, refs: pd.DataFrame, versions, out: Path, tag: str):
    ref_cost = {("A", s): c for s, c in zip(refs.seed, refs.lp_cost)}
    if "B" in versions:
        ref_cost.update({("B", s): c for s, c in zip(refs.seed, refs.slsqp_cost)})
    runs["ref"] = [ref_cost[(v, s)] for v, s in zip(runs.version, runs.seed)]
    runs["ecart_relatif"] = (runs.objectif - runs.ref) / runs.ref.abs()

    main = runs[runs.ecriture == "centree"]

    def gaps(algo, v):
        d = main[(main.algo == algo) & (main.version == v)].sort_values("seed")
        return d.ecart_relatif.to_numpy(), d.seed.to_numpy()

    # Famille principale (4 tests, Holm 4)
    fam = []
    for a, b, v in MAIN_FAMILY:
        if v not in versions:
            continue
        xa, sa = gaps(a, v)
        xb, sb = gaps(b, v)
        assert np.array_equal(sa, sb)
        w = wilcoxon_paired(xa, xb)
        fam.append({"donnees": tag, "test": f"{a} vs {b}, version {v}", "a": a, "b": b, "version": v,
                    "n": w["n"], "n_non_egaux": w["n_nonzero"], "p_brute": w["p"],
                    "r_signe_a_moins_b": w["rank_biserial"], "mediane_diff_a_moins_b": w["median_diff"],
                    "scenarios_gagnes_a": int(np.sum(xa < xb)), "scenarios_gagnes_b": int(np.sum(xb < xa)),
                    "egalites": int(np.sum(xa == xb))})
    fam = pd.DataFrame(fam)
    fam["p_holm_4"] = holm(fam.p_brute.to_numpy()) if len(fam) else []
    # Holm sur 4 tests comme prévu au plan (si une version est retirée, m = nombre de tests réalisés).
    fam["significatif_0_05"] = fam.p_holm_4 < 0.05
    fam["sens"] = np.where(fam.r_signe_a_moins_b < 0, "a meilleur (écart plus petit)",
                           np.where(fam.r_signe_a_moins_b > 0, "b meilleur", "aucun"))
    fam.to_csv(out / "famille_principale.csv", index=False)

    # Résumé des écarts
    summ = []
    for v in versions:
        for a in ALGOS:
            x, _ = gaps(a, v)
            d = main[(main.algo == a) & (main.version == v)]
            summ.append({"donnees": tag, "version": v, "algo": a, "n": len(x),
                         "mediane": float(np.median(x)), "q1": q(x, .25), "q3": q(x, .75),
                         "min": float(np.min(x)), "max": float(np.max(x)), "moyenne": float(np.mean(x)),
                         "non_realisables": int((~d.realisable).sum()),
                         "violation_max_kwh": float(d.max_violation.max()),
                         "temps_median_s": float(d.temps_s.median())})
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "ecarts_resume.csv", index=False)
    summ[["donnees", "version", "algo", "n", "non_realisables", "violation_max_kwh"]].to_csv(
        out / "non_realisables.csv", index=False)

    # Exploratoire : tests supplémentaires (p brutes + Holm sur cette famille exploratoire)
    expl = []
    for v in versions:
        for a, b in [("GWO", "RS"), ("PSO", "RS"), ("GWO", "regle_simple"), ("PSO", "regle_simple"),
                     ("GWO+controleur", "regle_simple"), ("RS", "aucune_batterie"), ("regle_simple", "aucune_batterie")]:
            xa, _ = gaps(a, v)
            xb, _ = gaps(b, v)
            w = wilcoxon_paired(xa, xb)
            expl.append({"donnees": tag, "statut": "exploratoire", "test": f"{a} vs {b}, version {v}",
                         "p_brute": w["p"], "r_signe_a_moins_b": w["rank_biserial"],
                         "mediane_diff_a_moins_b": w["median_diff"],
                         "scenarios_gagnes_a": int(np.sum(xa < xb)), "scenarios_gagnes_b": int(np.sum(xb < xa))})

    # Biais vers l'origine : version A, GWO et PSO, écriture décalée - centrée
    bias = []
    for a in ("GWO", "PSO"):
        c = runs[(runs.algo == a) & (runs.version == "A") & (runs.ecriture == "centree")].sort_values("seed")
        d = runs[(runs.algo == a) & (runs.version == "A") & (runs.ecriture == "decalee")].sort_values("seed")
        if d.empty:
            continue
        assert np.array_equal(c.seed.to_numpy(), d.seed.to_numpy())
        diff = d.ecart_relatif.to_numpy() - c.ecart_relatif.to_numpy()
        w = wilcoxon_paired(d.ecart_relatif.to_numpy(), c.ecart_relatif.to_numpy())
        bias.append({"donnees": tag, "statut": "exploratoire", "algo": a, "n": len(diff),
                     "mediane_ecart_centree": float(c.ecart_relatif.median()),
                     "q1_centree": q(c.ecart_relatif, .25), "q3_centree": q(c.ecart_relatif, .75),
                     "mediane_ecart_decalee": float(d.ecart_relatif.median()),
                     "q1_decalee": q(d.ecart_relatif, .25), "q3_decalee": q(d.ecart_relatif, .75),
                     "mediane_diff_decalee_moins_centree": float(np.median(diff)),
                     "q1_diff": q(diff, .25), "q3_diff": q(diff, .75),
                     "scenarios_pire_decalee": int(np.sum(diff > 0)), "scenarios_meilleur_decalee": int(np.sum(diff < 0)),
                     "non_realisables_centree": int((~c.realisable).sum()),
                     "non_realisables_decalee": int((~d.realisable).sum()),
                     "p_brute": w["p"], "r_signe_decalee_moins_centree": w["rank_biserial"]})
        expl.append({"donnees": tag, "statut": "exploratoire", "test": f"biais {a} : décalée vs centrée, version A",
                     "p_brute": w["p"], "r_signe_a_moins_b": w["rank_biserial"],
                     "mediane_diff_a_moins_b": float(np.median(diff)),
                     "scenarios_gagnes_a": int(np.sum(diff < 0)), "scenarios_gagnes_b": int(np.sum(diff > 0))})
    bias = pd.DataFrame(bias)
    bias.to_csv(out / "biais_origine.csv", index=False)
    expl = pd.DataFrame(expl)
    expl["p_holm_exploratoire"] = holm(expl.p_brute.to_numpy())
    expl.to_csv(out / "tests_exploratoires.csv", index=False)
    return runs, fam, summ, bias, expl


# ------------------------------------------------------------------ figures
COLORS = {"GWO": "#1f77b4", "GWO+controleur": "#9467bd", "PSO": "#ff7f0e", "RS": "#7f7f7f",
          "regle_simple": "#2ca02c", "aucune_batterie": "#8c564b", "solveur": "#000000"}


def fig_boxes(runs, versions, out, label):
    main = runs[runs.ecriture == "centree"]
    fig, axes = plt.subplots(1, len(versions), figsize=(6.5 * len(versions), 4.8), squeeze=False)
    for ax, v in zip(axes[0], versions):
        data = [main[(main.algo == a) & (main.version == v)].sort_values("seed").ecart_relatif.to_numpy() * 100
                for a in ALGOS]
        ax.boxplot(data, showfliers=True)
        ax.set_xticks(range(1, len(ALGOS) + 1), ALGOS, rotation=30, ha="right")
        ax.set_yscale("symlog", linthresh=1.0)
        ax.axhline(0, color="k", lw=0.8)
        ref = "linprog (optimum exact)" if v == "A" else "SLSQP (optimum local)"
        ax.set_title(f"Version {v} – écart relatif à {ref}")
        ax.set_ylabel("écart relatif (%) – échelle symlog")
        ax.grid(alpha=.3, axis="y")
    fig.suptitle(f"{label}\nbatterie de quartier, {len(main.seed.unique())} scénarios", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "ecarts_boites.png", dpi=140)
    plt.close(fig)


def fig_profile(runs, refs, out, label, seed):
    sc = en.make_scenario(seed)
    r = refs[refs.seed == seed].iloc[0]
    sel = runs[(runs.seed == seed) & (runs.version == "A") & (runs.ecriture == "centree")]
    sols = {"solveur": r.p_lp}
    for a in ("GWO", "PSO"):
        sols[a] = sel[sel.algo == a].iloc[0].p
    h = np.arange(en.T + 1)

    def st(v):
        return np.append(v, v[-1])

    fig, axes = plt.subplots(3, 1, figsize=(8.5, 8.5), sharex=True)
    axes[0].step(h, st(sc.load), where="post", label="charge")
    axes[0].step(h, st(sc.solar), where="post", label="solaire")
    ax2 = axes[0].twinx()
    ax2.step(h, st(sc.buy), where="post", color="r", ls=":", label="prix d'achat")
    ax2.set_ylabel("u.m./kWh (fictives)")
    axes[0].set_ylabel("kW")
    axes[0].legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    for name, p in sols.items():
        c = en.penalized(p, sc, "A")
        axes[1].step(h, st(p), where="post", color=COLORS[name], label=f"{name} (objectif {c:.2f})")
        axes[2].plot(np.arange(en.T + 1), np.concatenate([[sc.e0], en.soc(p, sc)]), "o-", ms=3,
                     color=COLORS[name], label=name)
    axes[1].axhline(0, color="k", lw=.6)
    axes[1].set_ylabel("p_t (kW) ; > 0 charge")
    axes[1].legend(fontsize=8)
    for y in (sc.e_min, sc.e_max, sc.e0):
        axes[2].axhline(y, color="grey", ls="--", lw=.7)
    axes[2].set_ylabel("niveau E_t (kWh)")
    axes[2].set_xlabel("heure")
    axes[2].legend(fontsize=8)
    fig.suptitle(f"{label}\nscénario {seed}, version A : solveur (linprog) contre GWO et PSO", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "profil_scenario.png", dpi=140)
    plt.close(fig)


def fig_bias(runs, out, label):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, a in zip(axes, ("GWO", "PSO")):
        c = runs[(runs.algo == a) & (runs.version == "A") & (runs.ecriture == "centree")].sort_values("seed")
        d = runs[(runs.algo == a) & (runs.version == "A") & (runs.ecriture == "decalee")].sort_values("seed")
        if d.empty:
            continue
        x, y = c.ecart_relatif.to_numpy() * 100, d.ecart_relatif.to_numpy() * 100
        for xi, yi in zip(x, y):
            ax.plot([0, 1], [xi, yi], color="grey", alpha=.4, lw=.8)
        ax.boxplot([x, y], positions=[0, 1], widths=.3, showfliers=False)
        ax.set_xticks([0, 1], ["centrée\np in [-50, 50]", "décalée\nu = p + 20 in [-30, 70]"])
        ax.set_yscale("symlog", linthresh=1.0)
        ax.set_title(f"{a} – version A")
        ax.set_ylabel("écart relatif à linprog (%) – symlog")
        ax.grid(alpha=.3, axis="y")
    fig.suptitle(f"{label}\ntest du biais vers l'origine (exploratoire)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "biais_origine.png", dpi=140)
    plt.close(fig)


# ------------------------------------------------------------------ principal
def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--versions", default="AB", choices=["AB", "A"])
    ap.add_argument("--n-scenarios", type=int, default=30)
    args = ap.parse_args()
    versions = tuple(args.versions)
    if args.quick:
        seeds, budget, out = list(range(1000, 1003)), 2000, ROOT / "results" / "energy" / "quick"
    else:
        if args.n_scenarios < 10:
            raise SystemExit("jamais moins de 10 scénarios")
        seeds, budget, out = list(range(args.n_scenarios)), 20000, ROOT / "results" / "energy"
    reduced = (not args.quick) and (versions != ("A", "B") or len(seeds) < 30)
    label = SYNTH + (" – MODE QUICK (graines 1000-1002, budget 2000)" if args.quick else "") \
        + (" – PROTOCOLE RÉDUIT" if reduced else "")
    tag = SYNTH
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    tasks = [(a, v, s, budget, False) for v in versions for a in en.ALGOS_STOCH for s in seeds]
    tasks += [(a, "A", s, budget, True) for a in ("GWO", "PSO") for s in seeds]
    # tâches longues d'abord
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        fut_refs = [ex.submit(ref_task, s, versions) for s in seeds]
        res = list(ex.map(algo_task, tasks, chunksize=1))
        refs = [f.result() for f in fut_refs]
    t_runs = time.perf_counter() - t_all
    print(f"[energie] {len(tasks)} runs + {len(seeds)} références en {t_runs:.1f} s (workers={args.workers})",
          flush=True)
    for s in seeds:
        res += deterministic_rows(s, versions)
    runs = pd.DataFrame(res)
    refs = pd.DataFrame(refs)
    # scénarios identiques entre algorithmes
    fp = runs.groupby("seed").scenario.nunique()
    assert (fp == 1).all(), "scénario différent entre algorithmes"
    assert all(refs.set_index("seed").scenario[s] == runs[runs.seed == s].scenario.iloc[0] for s in seeds)

    runs, fam, summ, bias, expl = analyse(runs, refs, versions, out, tag)

    cols = [c for c in runs.columns if c != "p"]
    r_out = runs[cols].copy()
    r_out.insert(0, "donnees", tag)
    r_out.to_csv(out / "runs_par_scenario.csv", index=False)
    pcols = pd.DataFrame(np.vstack(runs.p.to_numpy()), columns=[f"p{t}" for t in range(en.T)])
    sol = pd.concat([runs[["algo", "version", "ecriture", "seed"]].reset_index(drop=True), pcols], axis=1)
    sol.insert(0, "donnees", tag)
    sol.to_csv(out / "solutions.csv", index=False)
    ref_out = refs[[c for c in refs.columns if not c.startswith("p_")]].copy()
    ref_out.insert(0, "donnees", tag)
    ref_out.to_csv(out / "references.csv", index=False)

    fig_boxes(runs, versions, out, label)
    fig_profile(runs, refs, out, label, seeds[0])
    fig_bias(runs, out, label)

    t_total = time.perf_counter() - t_all
    dur = pd.DataFrame([
        {"donnees": tag, "etape": "runs_et_references_parallele", "secondes": t_runs, "workers": args.workers},
        {"donnees": tag, "etape": "total", "secondes": t_total, "workers": args.workers},
    ] + [{"donnees": tag, "etape": f"temps_median_run_{a}_{v}", "workers": 1,
          "secondes": float(runs[(runs.algo == a) & (runs.version == v) & (runs.ecriture == "centree")].temps_s.median())}
         for v in versions for a in en.ALGOS_STOCH]
      + [{"donnees": tag, "etape": "temps_median_linprog", "workers": 1, "secondes": float(refs.temps_lp_s.median())}]
      + ([{"donnees": tag, "etape": "temps_median_slsqp_4_demarrages", "workers": 1,
           "secondes": float(refs.temps_slsqp_s.median())}] if "B" in versions else []))
    dur.to_csv(out / "durees.csv", index=False)
    shas = pd.DataFrame([{"donnees": tag, "fichier": f"loupgris/{n}.py", "sha256": sha(ROOT / "loupgris" / f"{n}.py")}
                         for n in ("controller", "fuzzy", "hmm", "gwo", "baselines", "stats", "energy")])
    shas.to_csv(out / "empreintes_code.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n=== Famille principale (Holm 4)" + (" – QUICK, non confirmatoire" if args.quick else ""))
    print(fam.drop(columns=["donnees"]).to_string(index=False))
    print("\n=== Écarts relatifs")
    print(summ.drop(columns=["donnees"]).to_string(index=False))
    print("\n=== Biais (exploratoire)")
    print(bias.drop(columns=["donnees"]).T.to_string())
    print("\n=== Tests exploratoires")
    print(expl.drop(columns=["donnees"]).to_string(index=False))
    print("\n=== Références")
    print(ref_out.drop(columns=["donnees"]).describe().T.to_string())
    print(shas.to_string(index=False))
    print(f"durée totale {t_total:.1f} s")


if __name__ == "__main__":
    main()
