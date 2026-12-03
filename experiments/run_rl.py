"""Phase 2 : bandit contextuel de chasse (environnement SYNTHÉTIQUE).

Usage :
    .venv/bin/python experiments/run_rl.py --quick   # 5 graines, T = 500, results/rl/quick/
    .venv/bin/python experiments/run_rl.py           # protocole complet, results/rl/
    .venv/bin/python experiments/run_rl.py --reanalyse [--quick]
        # régénère figures et bloc auto de NOTES.md depuis les CSV existants,
        # SANS lancer aucun agent et sans réécrire aucun CSV

Protocole (plan déclaré par l'agent rl-edp dans results/rl/NOTES.md ; antériorité
non vérifiable par un tiers, aucun commit : toutes les comparaisons sont EXPLORATOIRES) :
- environnement de référence nu = 1 ; nu = 0 et nu = 0,5 pour l'effet de la part non linéaire ;
- agents : LinUCB, epsilon-greedy linéaire, aléatoire, oracle ;
- alpha (LinUCB) et eps (epsilon-greedy) choisis sur les graines 1000..1029,
  nu = 1, même horizon, critère = médiane du regret final, puis gelés ;
- 30 graines (0..29), T = 5 000, mêmes contextes et même bruit pour tous les
  agents à graine égale ;
- famille de 3 comparaisons (exploratoire) : LinUCB vs aléatoire, LinUCB vs
  epsilon-greedy, epsilon-greedy vs aléatoire, sur le regret final à nu = 1 ;
  Wilcoxon de Pratt apparié, rang-bisériale, Holm sur ces 3 tests.

SYNTHÉTIQUE : simulation jouet ; ne dit rien de vrais loups.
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

from loupgris import env as E  # noqa: E402
from loupgris.bandit import (  # noqa: E402
    EpsGreedyLinear,
    LinUCB,
    agent_seed,
    best_linear_policy_regret,
    make_agents,
    make_episode,
    run_agent,
)
from loupgris.common import ACTIONS  # noqa: E402
from loupgris.stats import StatLedger, holm, wilcoxon_paired  # noqa: E402

TAG = "SYNTHÉTIQUE"
AGENTS = ["LinUCB", "epsilon-greedy", "aléatoire", "oracle"]
COLORS = {"LinUCB": "#1f77b4", "epsilon-greedy": "#ff7f0e", "aléatoire": "#7f7f7f",
          "oracle": "#2ca02c"}
NU_MAIN = 1.0
NUS = [1.0, 0.5, 0.0]
ALPHAS = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
EPSS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3]
# Famille de 3 comparaisons, EXPLORATOIRE (plan non committé avant exécution).
FAMILY_3 = "trois_comparaisons_nu=1.0_exploratoire"
MAIN_FAMILY = [("LinUCB", "aléatoire"), ("LinUCB", "epsilon-greedy"),
               ("epsilon-greedy", "aléatoire")]
MARK_BEGIN = "<!-- DEBUT RESULTATS AUTO (généré par experiments/run_rl.py) -->"
MARK_END = "<!-- FIN RESULTATS AUTO -->"


def fr(x: float, nd: int = 1) -> str:
    """Nombre au format français."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n.d."
    return f"{x:.{nd}f}".replace(".", ",")


def fr_p(p: float) -> str:
    return f"{p:.2e}".replace(".", ",") if p < 1e-3 else fr(p, 4)


# ---------------------------------------------------------------------------
# Tâches (exécutées en parallèle)
# ---------------------------------------------------------------------------

def _tune_job(args):
    kind, param, seed, T = args
    env = E.HuntEnv(nu=NU_MAIN)
    ep = make_episode(env, T, seed)
    if kind == "LinUCB":
        ag = LinUCB(alpha=param, seed=agent_seed(seed, "LinUCB"))
    else:
        ag = EpsGreedyLinear(eps=param, seed=agent_seed(seed, "epsilon-greedy"))
    return kind, param, seed, float(run_agent(ag, ep)["regret"].sum())


def _campaign_job(args):
    nu, seed, T, alpha, eps = args
    env = E.HuntEnv(nu=nu)
    ep = make_episode(env, T, seed)
    out = {}
    for name, ag in make_agents(env, seed, alpha=alpha, eps=eps).items():
        res = run_agent(ag, ep)
        out[name] = {
            "cumreg": np.cumsum(res["regret"]),
            "reward": float(res["reward"].sum()),
            "exp_reward": float(ep.mu[np.arange(T), res["actions"]].sum()),
            "action_freq": np.bincount(res["actions"], minlength=len(ACTIONS)) / T,
        }
    return nu, seed, out


# ---------------------------------------------------------------------------
# Étapes
# ---------------------------------------------------------------------------

def env_diagnostic(n: int) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(12345)
    env0 = E.HuntEnv(nu=0.0)
    ctx = env0.sample_contexts(rng, n)
    best0 = env0.mean_rewards_ctx(ctx).argmax(axis=1)
    for nu in NUS:
        env = E.HuntEnv(nu=nu)
        mu = env.mean_rewards_ctx(ctx)
        best = mu.argmax(axis=1)
        srt = np.sort(mu, axis=1)
        row = {"donnees": TAG, "nu": nu, "n_contextes": n,
               "regret_par_tour_aleatoire": float(np.mean(mu.max(1) - mu.mean(1))),
               "regret_par_tour_meilleure_approx_lineaire": best_linear_policy_regret(env, n=n),
               "ecart_median_1er_2e": float(np.median(srt[:, -1] - srt[:, -2])),
               "frac_action_optimale_changee_vs_nu0": float(np.mean(best != best0))}
        for a, name in enumerate(ACTIONS):
            row[f"frac_optimale_{name}"] = float(np.mean(best == a))
        rows.append(row)
    return pd.DataFrame(rows)


def tune(tune_seeds, T, pool) -> tuple[pd.DataFrame, float, float]:
    jobs = [("LinUCB", a, s, T) for a in ALPHAS for s in tune_seeds]
    jobs += [("epsilon-greedy", e, s, T) for e in EPSS for s in tune_seeds]
    res = list(pool.map(_tune_job, jobs, chunksize=4))
    df = pd.DataFrame(res, columns=["agent", "parametre", "graine", "regret_final"])
    df.insert(0, "donnees", TAG)
    summ = (df.groupby(["agent", "parametre"])["regret_final"]
            .agg(mediane="median", q1=lambda x: x.quantile(0.25), q3=lambda x: x.quantile(0.75))
            .reset_index())
    summ.insert(0, "donnees", TAG)

    return (summ, *pick_params(summ))


def campaign(seeds, T, alpha, eps, pool):
    jobs = [(nu, s, T, alpha, eps) for nu in NUS for s in seeds]
    res = list(pool.map(_campaign_job, jobs, chunksize=2))
    rows, curves, freqs = [], {}, []
    for nu, seed, out in res:
        oracle_reward = out["oracle"]["reward"]
        for name, d in out.items():
            rows.append({"donnees": TAG, "nu": nu, "graine": seed, "agent": name,
                         "regret_final": float(d["cumreg"][-1]),
                         "regret_mi_parcours": float(d["cumreg"][T // 2 - 1]),
                         "recompense_esperee_totale": d["exp_reward"],
                         "recompense_observee_totale": d["reward"],
                         "ecart_recompense_observee_vs_oracle": d["reward"] - oracle_reward})
            curves[(nu, name, seed)] = d["cumreg"]
            freqs.append({"donnees": TAG, "nu": nu, "graine": seed, "agent": name,
                          **{f"freq_{a}": float(v) for a, v in zip(ACTIONS, d["action_freq"])}})
    return pd.DataFrame(rows), curves, pd.DataFrame(freqs)


def curve_quantiles(curves, seeds, T, n_points=200) -> pd.DataFrame:
    idx = np.unique(np.linspace(0, T - 1, n_points).astype(int))
    rows = []
    for nu in NUS:
        for name in AGENTS:
            M = np.stack([curves[(nu, name, s)] for s in seeds])[:, idx]
            q1, med, q3 = np.quantile(M, [0.25, 0.5, 0.75], axis=0)
            for j, t in enumerate(idx):
                rows.append({"donnees": TAG, "nu": nu, "agent": name, "t": int(t + 1),
                             "q1": q1[j], "mediane": med[j], "q3": q3[j]})
    return pd.DataFrame(rows)


def summary_table(runs: pd.DataFrame, T: int) -> pd.DataFrame:
    runs = runs.assign(regret_par_tour_2e_moitie=(runs.regret_final - runs.regret_mi_parcours)
                       / (T - T // 2))
    g = runs.groupby(["nu", "agent"])
    s = g["regret_final"].agg(mediane="median", q1=lambda x: x.quantile(0.25),
                               q3=lambda x: x.quantile(0.75), moyenne="mean",
                               minimum="min", maximum="max").reset_index()
    rnd = runs[runs.agent == "aléatoire"].set_index(["nu", "graine"])["regret_final"]
    ratio = runs.assign(ratio=lambda d: d["regret_final"].to_numpy()
                        / rnd.loc[list(zip(d.nu, d.graine))].to_numpy())
    s = s.merge(ratio.groupby(["nu", "agent"])["ratio"].median()
                .rename("ratio_median_regret_vs_aleatoire").reset_index())
    s["part_median_gain_oracle_capturee"] = 1.0 - s["ratio_median_regret_vs_aleatoire"]
    s = s.merge(g["regret_par_tour_2e_moitie"].median().rename("regret_par_tour_2e_moitie_median")
                .reset_index())
    s.insert(0, "donnees", TAG)
    return s


def statistics(runs: pd.DataFrame, seeds) -> tuple[pd.DataFrame, StatLedger]:
    led = StatLedger()

    def vec(nu, agent):
        d = runs[(runs.nu == nu) & (runs.agent == agent)].set_index("graine")
        return d.loc[list(seeds), "regret_final"].to_numpy()

    for nu in NUS:
        fam = FAMILY_3 if nu == NU_MAIN else f"exploratoire_nu={nu}"
        for a, b in MAIN_FAMILY:
            w = wilcoxon_paired(vec(nu, a), vec(nu, b))
            led.add("wilcoxon_pratt", fam, f"{a} vs {b}", w["p"], nu=nu, a=a, b=b,
                    n=w["n"], n_nonzero=w["n_nonzero"], stat=w["stat"],
                    rank_biserial=w["rank_biserial"], median_diff=w["median_diff"],
                    frac_a_meilleur=w["frac_a_better"])
    tab = led.table()
    # Holm de la famille de 3 comparaisons recalculé explicitement (3 tests seulement).
    main = tab["family"] == FAMILY_3
    np.testing.assert_allclose(tab.loc[main, "p_holm_local"], holm(tab.loc[main, "p"]))
    tab.insert(0, "donnees", TAG)
    return tab, led


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_curves(q: pd.DataFrame, out: Path, n_seeds: int, T: int):
    fig, axes = plt.subplots(1, len(NUS), figsize=(15, 4.6), sharey=True)
    for ax, nu in zip(axes, NUS):
        for name in AGENTS:
            d = q[(q.nu == nu) & (q.agent == name)]
            ax.plot(d.t, d.mediane, color=COLORS[name], label=name)
            ax.fill_between(d.t, d.q1, d.q3, color=COLORS[name], alpha=0.25, lw=0)
        ttl = "environnement de référence, exploratoire" if nu == NU_MAIN else "exploratoire"
        ax.set_title(f"ν = {nu:g} ({ttl})")
        ax.set_xlabel("tour t")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("regret cumulé (médiane, Q1–Q3)")
    axes[0].legend()
    fig.suptitle(f"{TAG} – bandit de chasse : regret cumulé, {n_seeds} graines, T = {T}")
    fig.tight_layout()
    fig.savefig(out / "regret_cumule.png", dpi=130)
    plt.close(fig)

    # Zoom sans l'aléatoire (échelle log), nu = 1 vs nu = 0.
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for name in ["LinUCB", "epsilon-greedy"]:
        for nu, ls in [(1.0, "-"), (0.0, "--")]:
            d = q[(q.nu == nu) & (q.agent == name)]
            ax.plot(d.t, d.mediane, ls, color=COLORS[name], label=f"{name}, nu = {nu}")
            ax.fill_between(d.t, d.q1, d.q3, color=COLORS[name], alpha=0.15, lw=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("tour t")
    ax.set_ylabel("regret cumulé (médiane, Q1–Q3)")
    ax.set_title(f"{TAG} – effet de la part non linéaire (nu = 1 vs nu = 0)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "regret_effet_non_lineaire.png", dpi=130)
    plt.close(fig)


def plot_final(runs: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    learners = ["LinUCB", "epsilon-greedy"]
    for ax, agents, ttl in [(axes[0], learners + ["aléatoire"], "regret final"),
                            (axes[1], learners, "regret final (agents qui apprennent)")]:
        pos, data, cols, labels = [], [], [], []
        for i, nu in enumerate(NUS):
            for j, name in enumerate(agents):
                d = runs[(runs.nu == nu) & (runs.agent == name)]["regret_final"]
                pos.append(i * (len(agents) + 1) + j)
                data.append(d.to_numpy())
                cols.append(COLORS[name])
                labels.append(f"{name}\nnu={nu}")
        bp = ax.boxplot(data, positions=pos, widths=0.7, patch_artist=True)
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c)
            patch.set_alpha(0.6)
        ax.set_xticks(pos)
        ax.set_xticklabels(labels, rotation=60, fontsize=7)
        ax.set_title(ttl)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle(f"{TAG} – regret final par graine")
    fig.tight_layout()
    fig.savefig(out / "regret_final_boites.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# NOTES
# ---------------------------------------------------------------------------

HYPOTHESES = f"""### Hypothèses de la simulation ({TAG})
1. Bandit contextuel, pas un processus de décision markovien : les contextes sont tirés i.i.d. et l'action choisie n'influence ni l'état, ni l'énergie, ni le stress suivants. Une vraie chasse est séquentielle (la traque mène à l'attaque, l'attaque coûte de l'énergie) ; ce n'est pas modélisé.
2. Loi des contextes : état ∈ (repos, recherche, traque, attaque) avec probabilités (0,30 ; 0,30 ; 0,25 ; 0,15), énergie ~ U(0,1), stress ~ U(0,1), indépendants entre eux (hypothèse irréaliste : un loup en attaque n'a pas la même distribution d'énergie qu'un loup au repos).
3. Récompense r = 1,0·gain − 0,5·coût − 1,0·risque + bruit, bruit ~ N(0 ; 0,3²) homoscédastique, indépendant entre tours et actions. Tables de gain, coût et risque choisies à la main (commentées dans `loupgris/env.py`), non estimées sur des données.
4. Gain = table état × action + pente en énergie ; « se_reposer » rapporte 0,45·(1 − énergie) (récupération).
5. Coût = dépense d'énergie de base + fatigue (1 − énergie), linéaire.
6. Risque = base + pente en stress (linéaire) + part non linéaire.
7. Part non linéaire (intensité nu ∈ [0,1], nu = 1 dans l'environnement de référence) : (NL1) le gain de « attaquer » est multiplié par (1 − nu) + nu·sigmoïde((énergie − 0,40)/0,05) ; (NL2) risque += nu·κ_a·stress²·(1 − énergie), κ = (0 ; 0,10 ; 0,35 ; 0,70 ; 0) pour (chercher, approcher, encercler, attaquer, se_reposer). À nu = 0, l'espérance est exactement linéaire dans les variables des agents (vérifié par test).
8. Les agents linéaires voient [one-hot(état), énergie, stress] (6 variables) ; ni interaction ni terme carré. La part non linéaire n'est pas représentable avec ces variables : par construction elle ne favorise pas LinUCB (LinUCB et epsilon-greedy partagent le même modèle ridge). Mesuré : elle pénalise davantage LinUCB, dont l'avantage sur epsilon-greedy diminue (voir « Effet de la part non linéaire »).
9. Oracle : connaît l'espérance vraie μ(x, a), jamais le bruit. Regret = pseudo-regret Σ_t [max_a μ(x_t, a) − μ(x_t, a_t)] (moins variable que le regret réalisé, qui est aussi rapporté dans `runs_par_graine.csv`).
10. Les données sont {TAG}S ; elles ne disent rien de vrais loups. La hiérarchie alpha/beta/delta est une abstraction (Mech 1999) et n'intervient pas ici.
"""


def notes_auto(cfg, diag, tune_summ, alpha, eps, summ, tab, durations, runs) -> str:
    L = [MARK_BEGIN, "", f"## Résultats ({TAG}) – mode {'quick' if cfg['quick'] else 'complet'}", ""]
    if cfg["quick"]:
        L += ["**Mode --quick : vérification que le script tourne, aucune conclusion à en tirer** "
              f"({len(cfg['seeds'])} graines, T = {cfg['T']}).", ""]
    L += [f"- Graines {cfg['seeds'][0]} à {cfg['seeds'][-1]} ({len(cfg['seeds'])}), horizon T = {cfg['T']}, "
          f"réglage sur les graines {cfg['tune_seeds'][0]} à {cfg['tune_seeds'][-1]}.",
          f"- Durées mesurées : diagnostic {fr(durations['diag'])} s, réglage {fr(durations['tune'])} s, "
          f"campagne {fr(durations['campaign'])} s, total {fr(durations['total'])} s.", ""]
    L += [HYPOTHESES, ""]

    L += ["### Diagnostic de l'environnement seul (`diagnostic_environnement.csv`)", "",
          "| nu | regret/tour aléatoire | regret/tour meilleure approx. linéaire | action optimale changée vs nu = 0 |",
          "|---|---|---|---|"]
    for _, r in diag.iterrows():
        L.append(f"| {r.nu} | {fr(r.regret_par_tour_aleatoire, 4)} | "
                 f"{fr(r.regret_par_tour_meilleure_approx_lineaire, 4)} | "
                 f"{fr(100 * r.frac_action_optimale_changee_vs_nu0)} % |")
    L += ["", "La « meilleure approximation linéaire » est la politique gloutonne des moindres carrés de μ sous la loi des contextes : "
          "c'est l'ordre de grandeur du regret par tour qu'un agent linéaire garde même avec des données infinies (biais de spécification ; "
          "un agent en ligne n'atteint pas forcément exactement cette politique, ses données n'étant pas tirées selon la même loi).", ""]

    L += ["### Réglage (graines de réglage, nu = 1, `reglage.csv`)", "",
          "| agent | paramètre | médiane | Q1 | Q3 |", "|---|---|---|---|---|"]
    for _, r in tune_summ.iterrows():
        L.append(f"| {r.agent} | {r.parametre} | {fr(r.mediane)} | {fr(r.q1)} | {fr(r.q3)} |")
    L += ["", f"Retenus (médiane minimale) : **alpha = {alpha}** pour LinUCB, **eps = {eps}** pour epsilon-greedy. "
          "Gelés pour toutes les expériences sur les graines 0 à 29 (nu = 1, 0,5 et 0).", ""]

    L += ["### Regret final par agent (`synthese.csv`)", "",
          "| nu | agent | médiane | Q1 | Q3 | ratio médian vs aléatoire | part du gain de l'oracle capturée |",
          "|---|---|---|---|---|---|---|"]
    for nu in NUS:
        for name in AGENTS:
            r = summ[(summ.nu == nu) & (summ.agent == name)].iloc[0]
            L.append(f"| {nu}{' (référence)' if nu == NU_MAIN else ''} | {name} | {fr(r.mediane)} | {fr(r.q1)} | "
                     f"{fr(r.q3)} | {fr(r.ratio_median_regret_vs_aleatoire, 3)} | "
                     f"{fr(100 * r.part_median_gain_oracle_capturee)} % |")
    L += ["", "Ratio = regret de l'agent / regret de l'aléatoire, graine par graine (médiane). "
          "Part du gain de l'oracle = 1 − ratio : fraction de l'écart de récompense espérée entre l'aléatoire et l'oracle que l'agent récupère. "
          "L'oracle a un regret nul par définition.", ""]

    main = tab[tab.family == FAMILY_3]
    L += ["### Famille de 3 comparaisons (EXPLORATOIRE, non préenregistrée ; nu = 1, Holm sur ces 3 tests ; `tests_statistiques.csv`)", "",
          "| comparaison (a vs b) | p brute | p Holm | rang-bisériale (a − b) | médiane des différences | graines où a < b | conclusion |",
          "|---|---|---|---|---|---|---|"]
    concl = {}
    for _, r in main.iterrows():
        if r.p_holm_local < 0.05:
            better = r.a if r.rank_biserial < 0 else r.b
            c = f"{better} a un regret plus faible (significatif après Holm)"
        else:
            c = "pas de différence significative après Holm"
        concl[(r.a, r.b)] = (r.p_holm_local < 0.05, r.rank_biserial)
        L.append(f"| {r.a} vs {r.b} | {fr_p(r.p)} | {fr_p(r.p_holm_local)} | {fr(r.rank_biserial, 3)} | "
                 f"{fr(r.median_diff)} | {int(round(r.frac_a_meilleur * len(cfg['seeds'])))}/{len(cfg['seeds'])} | {c} |")
    L += ["", "Convention : rang-bisériale < 0 ⇒ a a le plus petit regret (meilleur).", ""]
    sig, rb = concl[("LinUCB", "epsilon-greedy")]
    if sig and rb > 0:
        L += ["**LinUCB est battu par epsilon-greedy** sur l'environnement de référence nu = 1 (résultat exploratoire, rapporté tel quel).", ""]
    elif sig and rb < 0:
        L += ["LinUCB a un regret final médian plus faible qu'epsilon-greedy sur l'environnement de référence nu = 1 (résultat exploratoire ; voir plus bas la queue de distribution de LinUCB).", ""]
    else:
        L += ["LinUCB n'est pas significativement différent d'epsilon-greedy sur l'environnement de référence nu = 1 (résultat exploratoire).", ""]

    L += ["### Exploratoire : mêmes comparaisons à nu = 0,5 et nu = 0", "",
          "| nu | comparaison | p brute | p Holm (famille locale) | p Holm global (9 tests) | rang-bisériale |",
          "|---|---|---|---|---|---|"]
    for _, r in tab[tab.family != FAMILY_3].iterrows():
        L.append(f"| {r.nu} | {r.a} vs {r.b} | {fr_p(r.p)} | {fr_p(r.p_holm_local)} | {fr_p(r.p_holm_global)} | {fr(r.rank_biserial, 3)} |")
    L += ["", "Ces tests sont exploratoires, comme la famille à nu = 1 ; la colonne Holm global corrige sur les 9 tests de la campagne.", ""]

    # Effet de la part non linéaire.
    def med(nu, a):
        return float(summ[(summ.nu == nu) & (summ.agent == a)]["mediane"].iloc[0])

    bl = diag.set_index("nu")["regret_par_tour_meilleure_approx_lineaire"]
    late_lin = float(summ[(summ.nu == NU_MAIN) & (summ.agent == "LinUCB")]["regret_par_tour_2e_moitie_median"].iloc[0])
    L += ["### Effet de la part non linéaire (exploratoire)", ""]
    for a in ["LinUCB", "epsilon-greedy"]:
        L.append(f"- {a} : regret final médian {fr(med(0.0, a))} (nu = 0) → {fr(med(0.5, a))} (nu = 0,5) → {fr(med(1.0, a))} (nu = 1).")
    for nu in NUS:
        r2 = {a: float(summ[(summ.nu == nu) & (summ.agent == a)]["regret_par_tour_2e_moitie_median"].iloc[0])
              for a in ["LinUCB", "epsilon-greedy"]}
        L.append(f"- nu = {nu} : regret par tour sur la 2e moitié (médiane) LinUCB {fr(r2['LinUCB'], 4)}, "
                 f"epsilon-greedy {fr(r2['epsilon-greedy'], 4)} ; perte par tour de la meilleure approximation linéaire {fr(bl[nu], 4)} "
                 "(repère, pas un plancher).")
    L.append(f"- Perte de la meilleure approximation linéaire × T (repère, pas un plancher : un agent en ligne peut faire mieux "
             f"ou moins bien, ses données ne suivant pas la loi des contextes) : {fr(bl[0.0] * cfg['T'])} (nu = 0), "
             f"{fr(bl[0.5] * cfg['T'])} (nu = 0,5), {fr(bl[1.0] * cfg['T'])} (nu = 1). À nu = 1, LinUCB perd {fr(late_lin, 4)} par tour "
             f"en fin de parcours, contre {fr(bl[1.0], 4)} pour ce repère"
             + (" : il fait MIEUX que le repère, qui n'est donc pas un plancher." if late_lin < bl[1.0] else "."))
    # F-1 : la part non linéaire réduit l'avantage de LinUCB.
    def per_seed(nu, a):
        return runs[(runs.nu == nu) & (runs.agent == a)].set_index("graine")["regret_final"].sort_index()

    ratio_med = {nu: med(nu, "LinUCB") / med(nu, "epsilon-greedy") for nu in NUS}
    ratio_seed = {nu: float(np.median(per_seed(nu, "LinUCB") / per_seed(nu, "epsilon-greedy"))) for nu in NUS}
    L.append(f"- **La part non linéaire réduit l'avantage de LinUCB** : de nu = 0 à nu = 1, le regret médian de LinUCB augmente de "
             f"{fr(100 * (med(1.0, 'LinUCB') / med(0.0, 'LinUCB') - 1))} %, celui d'epsilon-greedy de "
             f"{fr(100 * (med(1.0, 'epsilon-greedy') / med(0.0, 'epsilon-greedy') - 1))} %. Rapport LinUCB / epsilon-greedy : "
             f"rapport des médianes {fr(ratio_med[0.0], 3)} → {fr(ratio_med[0.5], 3)} → {fr(ratio_med[1.0], 3)} ; "
             f"médiane des rapports par graine {fr(ratio_seed[0.0], 3)} → {fr(ratio_seed[0.5], 3)} → {fr(ratio_seed[1.0], 3)} "
             "(nu = 0 → 0,5 → 1).")
    L.append(f"- Aléatoire : {fr(med(0.0, 'aléatoire'))} (nu = 0), {fr(med(1.0, 'aléatoire'))} (nu = 1) ; "
             "les environnements diffèrent, donc les regrets bruts entre nu ne sont pas directement comparables : voir aussi le ratio vs aléatoire ci-dessus.")
    # F-5 : queue de distribution de LinUCB (résultat négatif partiel).
    L += ["", "### Queue de distribution de LinUCB (résultat négatif partiel, exploratoire)", ""]
    for nu in NUS:
        lu, eg = per_seed(nu, "LinUCB"), per_seed(nu, "epsilon-greedy")
        big = lu[lu > 150]
        worse = lu.index[(eg < lu).to_numpy()]
        L.append(f"- nu = {nu} : LinUCB dépasse 150 sur {len(big)}/{len(lu)} graines"
                 + (f" ({', '.join(f'{g} : {fr(v)}' for g, v in big.items())})" if len(big) else "")
                 + f", maximum {fr(lu.max())} ; epsilon-greedy fait mieux que LinUCB sur {len(worse)} graine(s)"
                 + (f" ({', '.join(str(g) for g in worse)})" if len(worse) else "") + ".")
    q_lin = summ[(summ.nu == NU_MAIN) & (summ.agent == "LinUCB")].iloc[0]
    L += ["", "Le seuil 150 est descriptif : il a été choisi APRÈS examen des données, lors de la relecture, et ne figurait pas au plan. "
          f"À nu = 1, LinUCB a une médiane de {fr(q_lin.mediane)} mais Q3 = {fr(q_lin.q3)} et un maximum de {fr(q_lin.maximum)} : "
          "la médiane cache une queue lourde, et sur une partie de ces graines epsilon-greedy fait mieux que LinUCB. "
          "C'est un résultat négatif partiel : l'avantage médian de LinUCB ne vaut pas pour toutes les graines quand la part non linéaire est présente.", ""]
    L += ["Figures : `regret_cumule.png` (médiane et Q1–Q3, 3 valeurs de nu), `regret_effet_non_lineaire.png` "
          "(LinUCB et epsilon-greedy, nu = 1 vs nu = 0, échelles log), `regret_final_boites.png`.", ""]
    L += [MARK_END]
    return "\n".join(L)


def write_notes(path: Path, auto: str, quick: bool):
    if quick or not path.exists():
        head = (f"# Module RL – bandit contextuel de chasse ({TAG}) – NOTES (mode --quick)\n\n"
                "Le plan déclaré par l'agent rl-edp (antériorité non vérifiable par un tiers, aucun commit) est dans `results/rl/NOTES.md`.\n\n") if quick else ""
        path.write_text(head + auto + "\n", encoding="utf-8")
        return
    txt = path.read_text(encoding="utf-8")
    if MARK_BEGIN in txt:
        before = txt.split(MARK_BEGIN)[0]
        after = txt.split(MARK_END, 1)[1] if MARK_END in txt else ""
    else:
        before, after = txt.rstrip("\n") + "\n\n", "\n"
    path.write_text(before + auto + after, encoding="utf-8")


# ---------------------------------------------------------------------------

def make_config(quick: bool) -> dict:
    """Configuration du protocole (graines de réglage disjointes de la campagne)."""
    if quick:
        return {"quick": True, "T": 500, "seeds": list(range(5)), "tune_seeds": list(range(1000, 1005)),
                "n_diag": 20_000, "out": ROOT / "results" / "rl" / "quick"}
    return {"quick": False, "T": 5000, "seeds": list(range(30)), "tune_seeds": list(range(1000, 1030)),
            "n_diag": 200_000, "out": ROOT / "results" / "rl"}


def pick_params(tune_summ: pd.DataFrame) -> tuple[float, float]:
    """Règle de choix : médiane minimale ; égalité → plus petite valeur."""
    def pick(agent):
        s = tune_summ[tune_summ.agent == agent].sort_values(["mediane", "parametre"])
        return float(s.iloc[0]["parametre"])

    return pick("LinUCB"), pick("epsilon-greedy")


def reanalyse(cfg: dict) -> None:
    """Figures et bloc auto de NOTES depuis les CSV existants. Aucun agent n'est
    lancé, aucun CSV n'est écrit."""
    out = cfg["out"]
    diag = pd.read_csv(out / "diagnostic_environnement.csv")
    tune_summ = pd.read_csv(out / "reglage.csv")
    alpha, eps = pick_params(tune_summ)
    runs = pd.read_csv(out / "runs_par_graine.csv")
    q = pd.read_csv(out / "regret_quantiles.csv")
    summ = pd.read_csv(out / "synthese.csv")
    tab = pd.read_csv(out / "tests_statistiques.csv")
    dur = pd.read_csv(out / "durees.csv").set_index("etape")["duree_s"].to_dict()
    plot_curves(q, out, len(cfg["seeds"]), cfg["T"])
    plot_final(runs, out)
    write_notes(out / "NOTES.md", notes_auto(cfg, diag, tune_summ, alpha, eps, summ, tab, dur, runs), cfg["quick"])
    print(f"[{TAG}] réanalyse depuis les CSV de {out} (aucun agent lancé) : alpha = {alpha}, eps = {eps}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--reanalyse", action="store_true",
                    help="figures + NOTES depuis les CSV existants, sans lancer d'agent")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()
    cfg = make_config(args.quick)
    if args.reanalyse:
        reanalyse(cfg)
        return
    out = cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    dur = {}

    t = time.perf_counter()
    diag = env_diagnostic(cfg["n_diag"])
    diag.to_csv(out / "diagnostic_environnement.csv", index=False)
    dur["diag"] = time.perf_counter() - t

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        t = time.perf_counter()
        tune_summ, alpha, eps = tune(cfg["tune_seeds"], cfg["T"], pool)
        tune_summ.to_csv(out / "reglage.csv", index=False)
        dur["tune"] = time.perf_counter() - t
        print(f"[{TAG}] réglage : alpha = {alpha}, eps = {eps} ({dur['tune']:.1f} s)")

        t = time.perf_counter()
        runs, curves, freqs = campaign(cfg["seeds"], cfg["T"], alpha, eps, pool)
        dur["campaign"] = time.perf_counter() - t

    runs.to_csv(out / "runs_par_graine.csv", index=False)
    freqs.to_csv(out / "frequences_actions.csv", index=False)
    q = curve_quantiles(curves, cfg["seeds"], cfg["T"])
    q.to_csv(out / "regret_quantiles.csv", index=False)
    summ = summary_table(runs, cfg["T"])
    summ.to_csv(out / "synthese.csv", index=False)
    tab, _ = statistics(runs, cfg["seeds"])
    tab.to_csv(out / "tests_statistiques.csv", index=False)
    plot_curves(q, out, len(cfg["seeds"]), cfg["T"])
    plot_final(runs, out)
    dur["total"] = time.perf_counter() - t0
    pd.DataFrame([{"donnees": TAG, "etape": k, "duree_s": v} for k, v in dur.items()]).to_csv(
        out / "durees.csv", index=False)
    write_notes(out / "NOTES.md", notes_auto(cfg, diag, tune_summ, alpha, eps, summ, tab, dur, runs), cfg["quick"])

    pd.set_option("display.width", 200)
    print(summ[["nu", "agent", "mediane", "q1", "q3", "ratio_median_regret_vs_aleatoire"]].to_string(index=False))
    print(tab[["family", "label", "p", "p_holm_local", "p_holm_global", "rank_biserial", "median_diff"]].to_string(index=False))
    print(f"[{TAG}] durées : " + ", ".join(f"{k} {v:.1f} s" for k, v in dur.items()))


if __name__ == "__main__":
    main()
