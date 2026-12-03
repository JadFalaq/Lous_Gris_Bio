"""Phase 2, module contrôle : ablation du contrôleur (SYNTHÉTIQUE) et HMM des
régimes de mouvement sur données GPS réelles (Latham Alberta).

Usage :
    .venv/bin/python experiments/run_control.py --quick          # petit protocole, graines >= 1000
    .venv/bin/python experiments/run_control.py                  # protocole complet
    .venv/bin/python experiments/run_control.py --part ablation  # seulement l'ablation
    .venv/bin/python experiments/run_control.py --part hmm       # seulement le HMM réel
    .venv/bin/python experiments/run_control.py --reanalyse      # ablation : tables / figures depuis
                                                                 # runs_ablation.pkl.gz (aucun run)

Sorties : results/control/ (complet) ou results/control/quick/ (--quick).
Ce script n'écrit JAMAIS dans results/control/NOTES.md (dont la section
« Plan fixé avant exécution » ne doit pas être modifiée).

Partie A : ablation (plan fixé AVANT exécution, results/control/NOTES.md)
--------------------------------------------------------------------------
Trois variantes sur multipack_optimize (3 meutes de 10, migration toutes les
10 itérations) : GWO linéaire (a 2 -> 0, taux 0,1), Flou, HMM + flou.
D = 10, budget 100 000, graines 0..29, 10 problèmes (5 fonctions, décalées
et non décalées, décalages de la phase 1). Erreur avec plancher 1e-8.
Famille principale : 3 comparaisons x 10 problèmes = 30 Wilcoxon de Pratt,
Holm sur ces 30. Taille d'effet : rang-bisériale appariée de d = A - B
(r < 0 : A a les plus petites erreurs). Tout le reste est exploratoire.
Le mode --quick utilise les graines 1000..1002 (hors graines du plan) et un
budget de 3 000 : il ne sert qu'à vérifier que le script tourne.
Aucun réglage des règles ni du HMM du contrôleur (ni sur ces graines, ni sur
d'autres).

Partie B : HMM des régimes de mouvement sur données réelles
-----------------------------------------------------------
Pas fournis par loupgris.data (agent supervise) : make_steps(load_latham(),
dt_h=2, tol_min=15, max_dop=None | 6). Séquences = segments (jamais
enchaînés). Observations (choix justifiés dans les NOTES) :
  y1 = ln(max(longueur du pas, 1 m)) ; y2 = cos(angle de virage), MANQUANT
  (NaN, marginalisé) quand l'angle est indéfini (premier pas d'un segment) ou
  quand le pas courant ou précédent est très court (< 50 m, bruit GPS ;
  seuil de loupgris.data).
Normalisation (moyenne, écart-type) apprise sur l'entraînement seul ; les
log-vraisemblances sont rapportées dans les unités d'origine (jacobien).
K = 1 (référence sans dynamique), 2, 3, 4. Critères, fixés avant de lancer la
partie B : (i) vraisemblance hors échantillon par pas, leave-one-wolf-out
(critère principal) ; (ii) découpage temporel purgé (2 plis à fenêtre
croissante, coupures aux quantiles 0,6 et 0,8 des dates de début de pas,
purge de 72 h de part et d'autre de la coupure, test jusqu'à la coupure
suivante) ; (iii) BIC sur toutes les données.
Les régimes sont décrits par leurs statistiques, SANS étiquette de
comportement (pas de repos / recherche / traque / attaque).
Graines : chaque ajustement utilise 10 initialisations
np.random.default_rng((HMM_SEED, i)), i = 0..9, HMM_SEED = 2026.
"""

from __future__ import annotations

import argparse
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

from loupgris.benchmarks import FUNCTIONS, make_benchmark  # noqa: E402
from loupgris.common import STATES  # noqa: E402
from loupgris.controller import FuzzyController, HMMFuzzyController  # noqa: E402
from loupgris.fuzzy import RULE_NAMES, RULES, firing_strengths  # noqa: E402
from loupgris.gwo import multipack_optimize  # noqa: E402
from loupgris.hmm import GaussianHMM, Packed, baum_welch, bic  # noqa: E402
from loupgris.stats import friedman, holm, wilcoxon_paired  # noqa: E402

# ------------------------------------------------------------ protocole (A)
DIM = 10
BUDGET = 100_000
SEEDS = list(range(30))
QUICK_SEEDS = [1000, 1001, 1002]
QUICK_BUDGET = 3_000
ZERO_TOL = 1e-8
FAIL_THRESHOLD = {"sphere": 1e-6, "rosenbrock": 1e-2, "rastrigin": 1e-2, "ackley": 1e-2, "griewank": 1e-2}
ALPHA = 0.05
VARIANTS = {"lineaire": "GWO linéaire", "flou": "Flou", "hmm_flou": "HMM + flou"}
MAIN_COMPARISONS = [("lineaire", "flou"), ("lineaire", "hmm_flou"), ("flou", "hmm_flou")]
N_TRAJ = 51        # points de trajectoire (fraction de budget consommée)
N_CURVE = 101      # points de courbe de convergence
# Palette de référence (skill dataviz), emplacements fixes.
COL = {"lineaire": "#257de0", "flou": "#f47230", "hmm_flou": "#00b894"}
CAT4 = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SYNTH = "SYNTHÉTIQUE (fonctions de test)"
HMM_WARN = "HMM du contrôleur : paramètres fixés a priori, analogie algorithmique, NON appris sur des loups"

# ------------------------------------------------------------ protocole (B)
HMM_SEED = 2026
HMM_N_INIT = 10
HMM_MAX_ITER = 500
HMM_TOL = 1e-7
HMM_MIN_VAR = 1e-3          # plancher de variance, unités standardisées
K_LIST = [1, 2, 3, 4]
TEMP_CUTS = [0.6, 0.8]
PURGE_H = 72.0
DATA_PATH = ROOT / "data" / "Latham Alberta Wolves.csv"


def problem_label(fn: str, shifted: bool) -> str:
    return f"{fn}_{'dec' if shifted else 'nondec'}"


def fmt(x: float) -> str:
    if x is None or not np.isfinite(x):
        return "nan"
    if x == 0:
        return "0"
    return f"{x:.3g}" if 1e-3 <= abs(x) < 1e4 else f"{x:.2e}"


# ===================================================================== A
class Recorder:
    """Enveloppe transparente d'un contrôleur : enregistre, à chaque pas, les
    degrés des 27 règles (recalculés sur les entrées effectives du flou) et la
    croyance du HMM. Ne modifie aucune sortie."""

    def __init__(self, ctrl):
        self.ctrl = ctrl
        self.reset()

    def reset(self) -> None:
        self.ctrl.reset()
        self.w: list[np.ndarray] = []
        self.inputs: list[tuple] = []
        self.belief: list[np.ndarray] = []

    def step(self, energy, stress, distance):
        out = self.ctrl.step(energy, stress, distance)
        e, s, d = self.ctrl.last_inputs
        self.inputs.append((s, d))
        self.w.append(firing_strengths(e, s, d))
        b = getattr(self.ctrl, "belief", None)
        if b is not None:
            self.belief.append(b)
        return out


def run_one(task: tuple) -> dict:
    variant, fn, shifted, seed, budget = task
    f = make_benchmark(fn, DIM, shifted=shifted, seed=seed)
    rec = None
    if variant == "flou":
        rec = Recorder(FuzzyController())
    elif variant == "hmm_flou":
        rec = Recorder(HMMFuzzyController())
    log: list = []
    t0 = time.perf_counter()
    res = multipack_optimize(f, DIM, f.lb, f.ub, budget, seed, controller=rec, log=log)
    dt = time.perf_counter() - t0
    assert res.n_evals == budget and len(res.history) == budget
    err = float(res.best_f - f.f_star)
    err_hist = res.history - f.f_star
    u = np.array([r["n_evals"] for r in log]) / budget          # fraction consommée
    grid = np.linspace(0, 1, N_TRAJ)
    ix = np.minimum(np.searchsorted(u, grid), len(u) - 1)
    traj = {k: np.array([log[i][k] for i in ix]) for k in ("a", "rate", "stress", "distance")}
    out = {
        "variant": variant, "fonction": fn, "decale": shifted, "probleme": problem_label(fn, shifted),
        "graine": seed, "budget": budget, "n_evals": res.n_evals, "best_f": float(res.best_f),
        "erreur": err, "erreur_plancher": err if err >= ZERO_TOL else 0.0,
        "erreur_mi_budget": float(err_hist[budget // 2 - 1]),
        "echec": bool(err > FAIL_THRESHOLD[fn]), "n_iter": len(log),
        "a_moyen": float(np.mean([r["a"] for r in log])),
        "taux_moyen_epoques_migration": float(np.mean([r["rate"] for r in log[9::10]])) if len(log) >= 10 else np.nan,
        "n_migrants_total": int(sum(r["n_migrants"] for r in log)),
        "duree_s": dt,
        "_traj": traj,
        "_curve": err_hist[np.unique(np.linspace(1, budget, N_CURVE).astype(int)) - 1].copy(),
    }
    if rec is not None:
        W = np.array(rec.w)                                    # (n_iter, 27)
        terc = np.minimum((u * 3).astype(int), 2)           # tiers du budget
        top = (W == W.max(axis=1, keepdims=True)).astype(float)
        top /= top.sum(axis=1, keepdims=True)               # ex aequo partagés
        out["_act"] = {
            "frac_active": (W > 0).mean(axis=0),
            "mean_strength": W.mean(axis=0),
            "frac_dominant": top.mean(axis=0),
            **{f"frac_active_t{k}": (W[terc == k] > 0).mean(axis=0) if np.any(terc == k) else np.full(27, np.nan)
               for k in range(3)},
        }
        inp = np.array(rec.inputs)
        out["_traj"]["s_in"] = inp[ix, 0]
        out["_traj"]["d_in"] = inp[ix, 1]
        if rec.belief:
            B = np.array(rec.belief)
            out["_belief_traj"] = B[ix]
            out["_occupation"] = np.bincount(B.argmax(axis=1), minlength=len(STATES)) / len(B)
    return out


def run_campaign(seeds, budget, workers) -> list[dict]:
    tasks = [(v, fn, sh, s, budget) for v in VARIANTS for fn in FUNCTIONS for sh in (False, True) for s in seeds]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        out = list(ex.map(run_one, tasks, chunksize=2))
    print(f"[ablation] {len(tasks)} runs en {time.perf_counter() - t0:.1f} s (workers={workers})", flush=True)
    return out


def main_family(df: pd.DataFrame, problems: list[str]) -> pd.DataFrame:
    rows = []
    for a, b in MAIN_COMPARISONS:
        for pb in problems:
            ea = df[(df.variant == a) & (df.probleme == pb)].sort_values("graine")
            eb = df[(df.variant == b) & (df.probleme == pb)].sort_values("graine")
            assert list(ea.graine) == list(eb.graine)
            xa, xb = ea.erreur_plancher.to_numpy(), eb.erreur_plancher.to_numpy()
            w = wilcoxon_paired(xa, xb)
            r = w["rank_biserial"]
            rows.append({
                "comparaison": f"{VARIANTS[a]} vs {VARIANTS[b]}", "A": VARIANTS[a], "B": VARIANTS[b],
                "probleme": pb, "n": w["n"], "n_paires_non_egales": w["n_nonzero"],
                "p_brute": w["p"], "r_signe": r,
                "sens": ("A meilleure" if r < 0 else "B meilleure" if r > 0 else "aucun"),
                "graines_gagnees_A": int(np.sum(xa < xb)), "graines_gagnees_B": int(np.sum(xb < xa)),
                "egalites": int(np.sum(xa == xb)),
                "mediane_A": float(np.median(xa)), "mediane_B": float(np.median(xb)),
                "echecs_A": int(ea.echec.sum()), "echecs_B": int(eb.echec.sum()),
            })
    out = pd.DataFrame(rows)
    out["p_holm_30"] = holm(out.p_brute.to_numpy())
    out["significatif_holm"] = out.p_holm_30 < ALPHA
    out.attrs["convention"] = "d = erreur(A) - erreur(B) ; r < 0 : A a les plus petites erreurs"
    return out


def analyse_ablation(runs: list[dict], outdir: Path, quick: bool) -> None:
    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in runs])
    df.to_csv(outdir / "runs_par_graine.csv", index=False)
    problems = [problem_label(fn, sh) for sh in (False, True) for fn in FUNCTIONS]

    # Famille principale (confirmatoire sauf en --quick).
    fam = main_family(df, problems)
    fam.to_csv(outdir / "comparaisons_principales.csv", index=False)

    # Exploratoire : synthèse, Friedman, échecs.
    g = df.groupby(["probleme", "variant"], sort=False)
    syn = g.erreur_plancher.agg(mediane="median", q25=lambda v: v.quantile(.25), q75=lambda v: v.quantile(.75),
                                moyenne="mean", maximum="max").reset_index()
    syn["n_echecs"] = g.echec.sum().values
    syn["a_moyen"] = g.a_moyen.mean().values
    syn["taux_moyen_epoques_migration"] = g.taux_moyen_epoques_migration.mean().values
    syn["duree_moyenne_s"] = g.duree_s.mean().values
    syn.to_csv(outdir / "synthese.csv", index=False)
    fr = []
    for pb in problems:
        M = np.column_stack([df[(df.variant == v) & (df.probleme == pb)].sort_values("graine").erreur_plancher
                             for v in VARIANTS])
        r = friedman(M)
        fr.append({"probleme": pb, "chi2": r["stat"], "p": r["p"],
                   **{f"rang_moyen_{v}": mr for v, mr in zip(VARIANTS, r["mean_ranks"])}})
    fr = pd.DataFrame(fr)
    fr["p_holm_10"] = holm(fr.p.to_numpy())
    fr.to_csv(outdir / "friedman_exploratoire.csv", index=False)
    ech = df.pivot_table(index=["probleme", "graine"], columns="variant", values="echec").reset_index()
    ech.to_csv(outdir / "echecs_par_graine.csv", index=False)

    # Activation des règles (exploratoire).
    act_rows = []
    for r in runs:
        if "_act" not in r:
            continue
        for j, name in enumerate(RULE_NAMES):
            act_rows.append({"variant": r["variant"], "probleme": r["probleme"], "graine": r["graine"],
                             "regle": name, **{k: v[j] for k, v in r["_act"].items()}})
    act = pd.DataFrame(act_rows)
    agg = act.groupby(["variant", "regle"]).agg(
        frac_active=("frac_active", "mean"), mean_strength=("mean_strength", "mean"),
        frac_dominant=("frac_dominant", "mean"), frac_active_debut=("frac_active_t0", "mean"),
        frac_active_milieu=("frac_active_t1", "mean"), frac_active_fin=("frac_active_t2", "mean"),
        frac_runs_jamais_active=("frac_active", lambda v: float(np.mean(v == 0)))).reset_index()
    rule_txt = {n: f"E={r[0]}, S={r[1]}, D={r[2]} -> a={r[3]}, taux={r[4]}" for n, r in zip(RULE_NAMES, RULES)}
    agg["regle_texte"] = agg.regle.map(rule_txt)
    agg.to_csv(outdir / "activation_regles.csv", index=False)
    act.groupby(["variant", "probleme", "regle"])[["frac_active", "frac_dominant"]].mean().reset_index() \
        .to_csv(outdir / "activation_regles_par_probleme.csv", index=False)

    # Occupation des états du HMM du contrôleur (exploratoire, analogie).
    occ = pd.DataFrame([{"probleme": r["probleme"], "graine": r["graine"],
                         **{s: o for s, o in zip(STATES, r["_occupation"])}} for r in runs if "_occupation" in r])
    occ.groupby("probleme")[list(STATES)].mean().reset_index().to_csv(
        outdir / "occupation_etats_hmm_controleur.csv", index=False)

    # Trajectoires (exploratoire).
    tr_rows = []
    grid = np.linspace(0, 1, N_TRAJ)
    for v in VARIANTS:
        sel = [r for r in runs if r["variant"] == v]
        for key in ("a", "rate", "stress", "distance", "s_in", "d_in"):
            if key not in sel[0]["_traj"]:
                continue
            M = np.array([r["_traj"][key] for r in sel])
            for i, uu in enumerate(grid):
                tr_rows.append({"variant": v, "grandeur": key, "fraction_budget": uu,
                                "q25": np.quantile(M[:, i], .25), "mediane": np.median(M[:, i]),
                                "q75": np.quantile(M[:, i], .75)})
    pd.DataFrame(tr_rows).to_csv(outdir / "trajectoires.csv", index=False)

    # Contrôle de cohérence : GWO linéaire = MP-3x10 de la phase 1 (mêmes graines).
    p1 = ROOT / "results" / "optim" / "runs_par_graine.csv"
    if not quick and p1.exists():
        ph1 = pd.read_csv(p1)
        ph1 = ph1[ph1.algo == "MP-3x10"][["probleme", "graine", "erreur"]]
        m = df[df.variant == "lineaire"].merge(ph1, on=["probleme", "graine"], suffixes=("", "_phase1"))
        n_eq = int(np.sum(m.erreur.to_numpy() == m.erreur_phase1.to_numpy()))
        pd.DataFrame([{"n_runs_compares": len(m), "n_identiques": n_eq}]).to_csv(
            outdir / "coherence_phase1.csv", index=False)

    figures_ablation(df, runs, fam, agg, outdir, quick)
    print_ablation(fam, syn, fr, agg, occ, df, quick)


def figures_ablation(df, runs, fam, agg, outdir: Path, quick: bool) -> None:
    tag = SYNTH + (" — MODE QUICK (graines 1000-1002, budget 3000)" if quick else "")
    budget = int(df.budget.iloc[0])
    xs = np.unique(np.linspace(1, budget, N_CURVE).astype(int))
    for sh in (False, True):
        fig, axes = plt.subplots(1, 5, figsize=(20, 4))
        for ax, fn in zip(axes, FUNCTIONS):
            pb = problem_label(fn, sh)
            for v, name in VARIANTS.items():
                C = np.array([r["_curve"] for r in runs if r["variant"] == v and r["probleme"] == pb])
                C = np.maximum(C, ZERO_TOL)
                ax.plot(xs, np.median(C, axis=0), color=COL[v], lw=2, label=name)
                ax.fill_between(xs, np.quantile(C, .25, axis=0), np.quantile(C, .75, axis=0), color=COL[v], alpha=.15)
            ax.set_yscale("log")
            ax.set_title(pb)
            ax.set_xlabel("évaluations")
            ax.grid(alpha=.3, lw=.5)
        axes[0].set_ylabel("erreur (médiane, IQR ; plancher 1e-8)")
        axes[0].legend(frameon=False)
        fig.suptitle(f"Convergence, multi-meutes 3x10 — {'décalé' if sh else 'non décalé'} — {tag}\n{HMM_WARN}",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(outdir / f"convergence_{'decale' if sh else 'non_decale'}.png", dpi=110)
        plt.close(fig)

    # Trajectoires de a et du taux (tous problèmes confondus).
    tr = pd.DataFrame([{"variant": r["variant"], **{k: r["_traj"][k] for k in ("a", "rate")}} for r in runs])
    grid = np.linspace(0, 1, N_TRAJ)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key, lab in zip(axes, ("a", "rate"), ("a", "taux de migration")):
        for v, name in VARIANTS.items():
            M = np.vstack(tr[tr.variant == v][key].to_numpy())
            ax.plot(grid, np.median(M, axis=0), color=COL[v], lw=2, label=name)
            ax.fill_between(grid, np.quantile(M, .1, axis=0), np.quantile(M, .9, axis=0), color=COL[v], alpha=.15)
        ax.set_xlabel("fraction du budget consommée")
        ax.set_ylabel(lab)
        ax.grid(alpha=.3, lw=.5)
    axes[0].legend(frameon=False)
    fig.suptitle(f"Trajectoires des paramètres (médiane et déciles 10-90 % sur 10 problèmes x graines) — {tag}"
                 f"\n{HMM_WARN}", fontsize=10)
    fig.tight_layout()
    fig.savefig(outdir / "trajectoires_a_taux.png", dpi=110)
    plt.close(fig)

    # Activation des règles.
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharey=True)
    for ax, v in zip(axes, ("flou", "hmm_flou")):
        a = agg[agg.variant == v].set_index("regle").loc[list(RULE_NAMES)]
        M = a[["frac_active_debut", "frac_active_milieu", "frac_active_fin", "frac_dominant"]].to_numpy()
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(4), ["active\ndébut", "active\nmilieu", "active\nfin", "dominante\n(tout)"])
        ax.set_yticks(range(27), [f"{n} {r[0][:3]}/{r[1][:3]}/{r[2][:3]}" for n, r in zip(RULE_NAMES, RULES)],
                      fontsize=7)
        for i in range(27):
            for j in range(4):
                ax.text(j, i, f"{M[i, j]:.2f}" if M[i, j] > 0 else "0", ha="center", va="center", fontsize=6,
                        color="white" if M[i, j] > .6 else "#191919")
        ax.set_title(VARIANTS[v])
    fig.colorbar(im, ax=axes, shrink=.6, label="fraction des itérations")
    fig.suptitle(f"Activation des 27 règles (E/S/D = énergie/stress/distance) — {tag}\n{HMM_WARN}", fontsize=9)
    fig.savefig(outdir / "activation_regles.png", dpi=110)
    plt.close(fig)

    # Croyance du HMM du contrôleur au fil du budget.
    B = np.array([r["_belief_traj"] for r in runs if "_belief_traj" in r])
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, s in enumerate(STATES):
        ax.plot(grid, B[:, :, k].mean(axis=0), color=CAT4[k], lw=2, label=s)
    ax.set_xlabel("fraction du budget consommée")
    ax.set_ylabel("croyance filtrée moyenne")
    ax.set_ylim(0, 1)
    ax.grid(alpha=.3, lw=.5)
    ax.legend(frameon=False)
    ax.set_title(f"États du HMM du contrôleur — {tag}\n{HMM_WARN}", fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "etats_hmm_controleur.png", dpi=110)
    plt.close(fig)


def print_ablation(fam, syn, fr, agg, occ, df, quick) -> None:
    print("\n=== Famille principale (30 tests, Holm sur 30)" + (" — QUICK, non confirmatoire" if quick else ""))
    print("convention : d = erreur(A) - erreur(B) ; r < 0 : A meilleure")
    cols = ["comparaison", "probleme", "p_brute", "p_holm_30", "r_signe", "sens", "graines_gagnees_A",
            "graines_gagnees_B", "egalites", "mediane_A", "mediane_B"]
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_rows", 100):
        print(fam[cols].to_string(index=False, float_format=fmt))
        print("\n=== Synthèse (exploratoire)")
        print(syn.to_string(index=False, float_format=fmt))
        print("\n=== Friedman (exploratoire)")
        print(fr.to_string(index=False, float_format=fmt))
        print("\n=== Activation des règles (exploratoire)")
        print(agg.drop(columns="regle_texte").to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print("\n=== Occupation (argmax croyance) des états du HMM du contrôleur (analogie)")
        print(occ.groupby("probleme")[list(STATES)].mean().to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"\nDurée totale des runs (somme) : {df.duree_s.sum():.0f} s")


# ===================================================================== B
def load_steps(max_dop):
    from loupgris.data import load_latham, make_steps   # API de l'agent supervise
    df = load_latham(DATA_PATH)
    st = make_steps(df, dt_h=2, tol_min=15, max_dop=max_dop)
    st = st.sort_values(["segment_id", "step_idx"]).reset_index(drop=True)
    st["y1"] = np.log(np.maximum(st.step_m.to_numpy(float), 1.0))
    st["y2"] = np.cos(st.turn_rad.to_numpy(float))       # NaN si angle indéfini / pas court
    return st


def sequences(st: pd.DataFrame) -> list[np.ndarray]:
    """Une séquence par segment (pas consécutifs), jamais d'enchaînement."""
    out = []
    for _, g in st.groupby("segment_id", sort=True):
        g = g.sort_values("step_idx")
        # Un segment tronqué par une fenêtre de temps reste contigu (fenêtre = intervalle).
        assert np.all(np.diff(g.step_idx.to_numpy()) == 1)
        out.append(g[["y1", "y2"]].to_numpy(float))
    return out


def fit_standardization(train: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Moyenne et écart-type par coordonnée, appris sur l'ENTRAÎNEMENT seul (NaN ignorés)."""
    Xtr = np.concatenate(train)
    return np.nanmean(Xtr, axis=0), np.nanstd(Xtr, axis=0)


def standardize(S: list[np.ndarray], mu: np.ndarray, sd: np.ndarray) -> list[np.ndarray]:
    return [(X - mu) / sd for X in S]


def raw_loglik(model: GaussianHMM, S: list[np.ndarray], mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Log-vraisemblance de chaque séquence dans les unités d'ORIGINE.

    Le modèle est ajusté sur z = (x - mu) / sd. Changement de variable :
    log p(x) = log p(z) - sum_{t, j observés} log sd_j (jacobien ; une
    coordonnée manquante, marginalisée, n'apporte pas de terme)."""
    if not S:
        return np.array([])
    ll = model.score_each(standardize(S, mu, sd))
    logsd = np.log(sd)
    jac = np.array([np.sum((~np.isnan(X)) * logsd) for X in S])
    return ll - jac


def fit_task(task: dict) -> dict:
    """Ajuste un HMM sur train (normalisation apprise sur train seul), évalue sur test."""
    train, test, K = task["train"], task["test"], task["K"]
    mu, sd = fit_standardization(train)
    best, fits = baum_welch(standardize(train, mu, sd), K=K, seed=HMM_SEED, n_init=task["n_init"],
                            max_iter=task["max_iter"], tol=HMM_TOL, min_var=HMM_MIN_VAR)
    finals = np.array([m.loglik_history[-1] for m in fits])
    raw = GaussianHMM(pi=best.pi, A=best.A, means=best.means * sd + mu, variances=best.variances * sd ** 2)
    return {
        **{k: v for k, v in task.items() if k not in ("train", "test")},
        "ll_train": float(raw_loglik(best, train, mu, sd).sum()), "n_train": int(sum(len(X) for X in train)),
        "ll_test_each": raw_loglik(best, test, mu, sd), "n_test_each": np.array([len(X) for X in test]),
        "n_inits_near_best": int(np.sum(finals >= finals.max() - 0.1)),
        "n_converged": int(sum(m.converged for m in fits)), "n_iter_best": best.n_iter,
        "model": raw, "n_params": best.n_params(), "mu": mu, "sd": sd,
    }


def temporal_split(st: pd.DataFrame, q_cut: float, q_end: float | None):
    """Pli temporel purgé : coupure au quantile q_cut des dates de début de pas.

    Entraînement : pas finissant au plus tard PURGE_H avant la coupure. Test :
    pas commençant au plus tôt PURGE_H après la coupure (et finissant avant le
    quantile q_end s'il est donné). Écart entraînement -> test >= 2 PURGE_H.
    Garantie explicite : un segment présent dans l'entraînement est retiré du
    test (n'arrive jamais sur les données Latham : segments <= 72 pas = 144 h)."""
    t0 = st.t_start
    cut = t0.quantile(q_cut)
    end = t0.quantile(q_end) if q_end is not None else None
    purge = pd.Timedelta(hours=PURGE_H)
    tr = st[st.t_end <= cut - purge]
    te = st[st.t_start >= cut + purge]
    if end is not None:
        te = te[te.t_end <= end]
    te = te[~te.segment_id.isin(tr.segment_id)]
    return tr, te, cut


def record_api_version(outdir: Path) -> dict:
    """Trace la version EXACTE de loupgris/data.py utilisée (non committé au
    moment de la phase 2) : SHA-256, date de modification, date d'exécution.
    Ajoute une ligne à hmm_reel_version_api.csv (historique des exécutions)."""
    import datetime
    import hashlib
    p = ROOT / "loupgris" / "data.py"
    row = {"execution_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "fichier": "loupgris/data.py", "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
           "mtime_utc": datetime.datetime.fromtimestamp(p.stat().st_mtime, datetime.timezone.utc)
           .isoformat(timespec="seconds"), "sortie": str(outdir.relative_to(ROOT))}
    f = outdir / "hmm_reel_version_api.csv"
    pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)
    print(f"[hmm réel] data.py sha256={row['sha256']} mtime={row['mtime_utc']}", flush=True)
    return row


def run_hmm_real(outdir: Path, quick: bool, workers: int) -> None:
    api = record_api_version(outdir)
    n_init = 3 if quick else HMM_N_INIT
    max_iter = 40 if quick else HMM_MAX_ITER
    tasks, meta = [], {}
    for dop in (None, 6):
        st = load_steps(dop)
        dlab = "tous" if dop is None else "dop<=6"
        meta[dlab] = st
        wolves = sorted(st.wolf_id.unique(), key=lambda w: int(w) if str(w).isdigit() else str(w))
        # Découpages construits une fois, réutilisés pour chaque K.
        splits = [("complet", "tout", sequences(st), [])]
        for w in wolves:
            splits.append(("lowo", str(w), sequences(st[st.wolf_id != w]), sequences(st[st.wolf_id == w])))
        for i, q in enumerate(TEMP_CUTS):
            q_end = TEMP_CUTS[i + 1] if i + 1 < len(TEMP_CUTS) else None
            tr, te, cut = temporal_split(st, q, q_end)
            splits.append(("temporel", f"coupure_q{q}_{cut:%Y-%m-%d}", sequences(tr), sequences(te)))
        for K in K_LIST:
            for split, fold, train, test in splits:
                tasks.append({"dop": dlab, "K": K, "n_init": n_init, "max_iter": max_iter,
                              "split": split, "fold": fold, "train": train, "test": test})
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(fit_task, tasks))
    print(f"[hmm réel] {len(tasks)} ajustements en {time.perf_counter() - t0:.1f} s (workers={workers})", flush=True)
    analyse_hmm_real(res, meta, outdir, quick)
    after = record_api_version(outdir)
    if after["sha256"] != api["sha256"]:
        print("ATTENTION : loupgris/data.py a changé PENDANT l'exécution ; résultats à relancer.", flush=True)


def describe_regimes(model: GaussianHMM, st: pd.DataFrame) -> pd.DataFrame:
    """Statistiques descriptives des régimes (ordonnés par longueur de pas moyenne)."""
    order = np.argsort(model.means[:, 0])
    seqs = sequences(st)
    # z-scoring inutile pour Viterbi : modèle déjà dans les unités d'origine.
    path = np.concatenate([model.viterbi(X)[0] for X in seqs])
    gamma = np.concatenate([model.smooth(X) for X in seqs])
    evals, evecs = np.linalg.eig(model.A.T)
    stat = np.real(evecs[:, np.argmin(np.abs(evals - 1))])
    stat = stat / stat.sum()
    rows = []
    for rank, k in enumerate(order):
        sel = path == k
        g = st[sel]
        hr = g.hour_local.to_numpy(float)
        rows.append({
            "regime": f"régime {rank + 1}/{model.K}", "indice_interne": int(k),
            "moy_ln_pas": model.means[k, 0], "sd_ln_pas": np.sqrt(model.variances[k, 0]),
            "pas_geom_m": float(np.exp(model.means[k, 0])),
            "moy_cos_virage": model.means[k, 1], "sd_cos_virage": np.sqrt(model.variances[k, 1]),
            "p_stationnaire": float(stat[k]), "p_rester": float(model.A[k, k]),
            "sejour_moyen_h": float(2.0 / max(1e-12, 1 - model.A[k, k])),
            "frac_pas_viterbi": float(sel.mean()), "frac_pas_lissage": float(gamma[:, k].mean()),
            "n_pas_viterbi": int(sel.sum()),
            "mediane_pas_m": float(g.step_m.median()) if len(g) else np.nan,
            "q25_pas_m": float(g.step_m.quantile(.25)) if len(g) else np.nan,
            "q75_pas_m": float(g.step_m.quantile(.75)) if len(g) else np.nan,
            "frac_pas_courts": float(g.short_step.mean()) if len(g) else np.nan,
            "moy_cos_virage_obs": float(np.nanmean(np.cos(g.turn_rad))) if g.turn_rad.notna().any() else np.nan,
            "frac_angle_defini": float(g.turn_rad.notna().mean()) if len(g) else np.nan,
            "frac_nuit_20h_6h": float(np.mean((hr >= 20) | (hr < 6))) if len(g) else np.nan,
            "transitions_vers": " ".join(f"{model.A[k, j]:.3f}" for j in order),
        })
    return pd.DataFrame(rows)


def analyse_hmm_real(res: list[dict], meta: dict, outdir: Path, quick: bool) -> None:
    sel_rows, lowo_rows, temp_rows, reg = [], [], [], []
    for dlab, st in meta.items():
        n_obs = len(st)
        for K in K_LIST:
            full = [r for r in res if r["dop"] == dlab and r["K"] == K and r["split"] == "complet"][0]
            lowo = [r for r in res if r["dop"] == dlab and r["K"] == K and r["split"] == "lowo"]
            temp = [r for r in res if r["dop"] == dlab and r["K"] == K and r["split"] == "temporel"]
            for r in lowo:
                lowo_rows.append({"dop": dlab, "K": K, "loup": r["fold"], "n_test": int(r["n_test_each"].sum()),
                                  "ll_test": float(r["ll_test_each"].sum()),
                                  "ll_test_par_pas": float(r["ll_test_each"].sum() / r["n_test_each"].sum())})
            for r in temp:
                temp_rows.append({"dop": dlab, "K": K, "pli": r["fold"], "n_train": r["n_train"],
                                  "n_test": int(r["n_test_each"].sum()), "ll_test": float(r["ll_test_each"].sum()),
                                  "ll_test_par_pas": float(r["ll_test_each"].sum() / r["n_test_each"].sum())})
            ll_lowo = sum(float(r["ll_test_each"].sum()) for r in lowo)
            n_lowo = sum(int(r["n_test_each"].sum()) for r in lowo)
            ll_temp = sum(float(r["ll_test_each"].sum()) for r in temp)
            n_temp = sum(int(r["n_test_each"].sum()) for r in temp)
            sel_rows.append({
                "dop": dlab, "K": K, "n_params": full["n_params"], "n_pas": n_obs,
                "n_segments": int(st.segment_id.nunique()), "ll_complet": full["ll_train"],
                "BIC": bic(full["ll_train"], full["n_params"], n_obs),
                "AIC": -2 * full["ll_train"] + 2 * full["n_params"],
                "ll_lowo_par_pas": ll_lowo / n_lowo, "n_test_lowo": n_lowo,
                "ll_temporel_par_pas": ll_temp / n_temp, "n_test_temporel": n_temp,
                "inits_proches_meilleur_complet": full["n_inits_near_best"],
                "inits_convergees_complet": full["n_converged"],
            })
            if K >= 2:
                d = describe_regimes(full["model"], st)
                d.insert(0, "K", K)
                d.insert(0, "dop", dlab)
                reg.append(d)
    sel = pd.DataFrame(sel_rows)
    lowo = pd.DataFrame(lowo_rows)
    temp = pd.DataFrame(temp_rows)
    # Gains par loup (exploratoire) : nombre de loups où K bat K-1 hors échantillon.
    wins = []
    for dlab in meta:
        L = lowo[lowo.dop == dlab].pivot(index="loup", columns="K", values="ll_test_par_pas")
        for K in K_LIST[1:]:
            wins.append({"dop": dlab, "K": K, "loups_ou_K_bat_K_moins_1": int((L[K] > L[K - 1]).sum()),
                         "n_loups": len(L), "loups_ou_K_est_le_meilleur": int((L.idxmax(axis=1) == K).sum())})
    wins = pd.DataFrame(wins)
    regdf = pd.concat(reg, ignore_index=True)
    sel.to_csv(outdir / "hmm_reel_selection.csv", index=False)
    lowo.to_csv(outdir / "hmm_reel_lowo_par_loup.csv", index=False)
    temp.to_csv(outdir / "hmm_reel_temporel.csv", index=False)
    wins.to_csv(outdir / "hmm_reel_lowo_victoires.csv", index=False)
    regdf.to_csv(outdir / "hmm_reel_regimes.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print("\n=== HMM réel : sélection de K" + (" — QUICK" if quick else ""))
        print(sel.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print("\n=== LOWO : victoires par loup")
        print(wins.to_string(index=False))
        print("\n=== Temporel purgé")
        print(temp.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print("\n=== Régimes")
        print(regdf.drop(columns=["transitions_vers"]).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    figures_hmm_real(sel, regdf, meta, res, outdir, quick)


def figures_hmm_real(sel, regdf, meta, res, outdir: Path, quick: bool) -> None:
    tag = "Données RÉELLES Latham Alberta (Movebank doi:10.5441/001/1.7vr1k987, CC0)" + (" — QUICK" if quick else "")
    note = "Régimes de mouvement décrits par leurs statistiques : aucune étiquette comportementale"
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col, lab in zip(axes, ("ll_lowo_par_pas", "ll_temporel_par_pas", "BIC"),
                            ("log-vrais. hors éch. / pas (LOWO) ↑", "log-vrais. hors éch. / pas (temporel purgé) ↑",
                             "BIC (données complètes) ↓")):
        for i, (dlab, ls) in enumerate((("tous", "-"), ("dop<=6", "--"))):
            s = sel[sel.dop == dlab]
            ax.plot(s.K, s[col], ls, marker="o", ms=8, lw=2, color=CAT4[i], label=f"relevés : {dlab}")
        ax.set_xticks(K_LIST)
        ax.set_xlabel("K (nombre de régimes)")
        ax.set_title(lab, fontsize=9)
        ax.grid(alpha=.3, lw=.5)
    axes[0].legend(frameon=False)
    fig.suptitle(f"Choix de K — {tag}\n{note}", fontsize=9)
    fig.tight_layout()
    fig.savefig(outdir / "hmm_reel_selection.png", dpi=110)
    plt.close(fig)

    # Densités marginales par régime, K = 2, 3, 4 (relevés : tous).
    st = meta["tous"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for j, K in enumerate((2, 3, 4)):
        m = [r for r in res if r["dop"] == "tous" and r["K"] == K and r["split"] == "complet"][0]["model"]
        stat = regdf[(regdf.dop == "tous") & (regdf.K == K)]
        order = stat.indice_interne.to_numpy()
        for row, (col, xlab, xr) in enumerate((("y1", "ln(longueur du pas, m)", (0, 9.5)),
                                              ("y2", "cos(angle de virage)", (-1.2, 1.2)))):
            ax = axes[row, j]
            v = st[col].dropna().to_numpy()
            ax.hist(v, bins=60, range=xr, density=True, color="#c8c8c8", label="observé")
            x = np.linspace(*xr, 400)
            for rank, k in enumerate(order):
                w = stat.frac_pas_lissage.iloc[rank]
                dens = w * np.exp(-0.5 * (x - m.means[k, row]) ** 2 / m.variances[k, row]) / np.sqrt(
                    2 * np.pi * m.variances[k, row])
                ax.plot(x, dens, color=CAT4[rank], lw=2, label=f"régime {rank + 1}")
            ax.set_xlabel(xlab)
            ax.grid(alpha=.3, lw=.5)
            if row == 0:
                ax.set_title(f"K = {K}")
            if j == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"Régimes (gaussiennes pondérées par l'occupation) — {tag}\n{note}", fontsize=9)
    fig.tight_layout()
    fig.savefig(outdir / "hmm_reel_regimes.png", dpi=110)
    plt.close(fig)


# ===================================================================== main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--part", choices=["all", "ablation", "hmm"], default="all")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--reanalyse", action="store_true",
                    help="ablation : recalcule tables et figures depuis runs_ablation.pkl.gz (aucun run)")
    args = ap.parse_args()
    outdir = ROOT / "results" / "control" / ("quick" if args.quick else "")
    outdir.mkdir(parents=True, exist_ok=True)
    if args.reanalyse:
        analyse_ablation(pd.read_pickle(outdir / "runs_ablation.pkl.gz"), outdir, args.quick)
        return
    if args.part in ("all", "ablation"):
        seeds, budget = (QUICK_SEEDS, QUICK_BUDGET) if args.quick else (SEEDS, BUDGET)
        runs = run_campaign(seeds, budget, args.workers)
        pd.to_pickle(runs, outdir / "runs_ablation.pkl.gz")
        analyse_ablation(runs, outdir, args.quick)
    if args.part in ("all", "hmm"):
        run_hmm_real(outdir, args.quick, args.workers)


if __name__ == "__main__":
    main()
