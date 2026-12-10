"""Batterie de quartier sur DONNÉES RÉELLES OUVERTES (PVGIS, LCL) + HYPOTHÈSES.

Usage :
    .venv/bin/python -B experiments/run_energy_real.py --quick --workers 7   # 3 scénarios, budget 2000
    .venv/bin/python -B experiments/run_energy_real.py --workers 7           # protocole du plan

Plan fixé avant exécution : results/energy_real/NOTES.md. Sorties :
results/energy_real/ (complet) ou results/energy_real/quick/ (--quick, non confirmatoire).
Réductions possibles (à déclarer dans « Déviations ») : --versions A, --n-scenarios N (N >= 10).
Prérequis : scripts/fetch_energy_data.py (données dans data/energy/).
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
from loupgris import energy_real as er  # noqa: E402
from loupgris.stats import holm, wilcoxon_paired  # noqa: E402

LABEL = er.LABEL
ALGOS = list(er.ALGOS_STOCH) + ["regle_gloutonne", "aucune_batterie"]
MAIN_FAMILY = [("GWO", "PSO", "A"), ("GWO", "PSO", "B"),
               ("GWO+controleur", "GWO", "A"), ("GWO+controleur", "GWO", "B")]
SELL_SENS = (0.0, 0.21)


# ------------------------------------------------------------------ tâches (processus fils)
def _sc(scn, sell=er.SELL_PRICE):
    return er.make_problem(scn["load"], scn["solar"], sell=sell, seed=scn["i"])


def ref_task(args) -> dict:
    scn, versions = args
    sc = _sc(scn)
    t0 = time.perf_counter()
    lp = er.solve_lp(sc)
    out = {"i": scn["i"], "scenario": er.fingerprint(sc), "lp_cost": lp.cost, "lp_solver_obj": lp.solver_obj,
           "lp_simultane_max": lp.info["simultane_max"], "lp_g_simultane_max": lp.info["g_simultane_max"],
           "lp_violation": lp.info["violation"], "lp_realisable": bool(en.is_feasible(lp.p, sc)), "p_lp": lp.p,
           "temps_lp_s": time.perf_counter() - t0}
    if "B" in versions:
        t1 = time.perf_counter()
        sq = er.solve_slsqp(sc, lp.p)
        out.update({"slsqp_cost": sq.cost, "slsqp_solver_obj": sq.solver_obj, "slsqp_start": sq.info["start"],
                    "slsqp_violation": sq.info["violation"], "slsqp_realisable": bool(en.is_feasible(sq.p, sc)),
                    "slsqp_n_success": sum(v["success"] for v in sq.info["per_start"].values()),
                    "slsqp_ecart_demarrages": max(v["obj"] for v in sq.info["per_start"].values()) - sq.cost,
                    "lp_evalue_en_B": float(er.penalized(lp.p, sc, "B")),
                    "p_slsqp": sq.p, "temps_slsqp_s": time.perf_counter() - t1})
    return out


def algo_task(args) -> dict:
    algo, version, scn, budget, shifted, sell = args
    sc = _sc(scn, sell)
    r = er.run_algorithm(algo, sc, version, scn["i"], budget, shifted)
    r["i"] = scn["i"]
    r["revente"] = sell
    return r


def deterministic_rows(scn, versions, sell=er.SELL_PRICE) -> list[dict]:
    sc = _sc(scn, sell)
    rows = []
    for name, fn in (("regle_gloutonne", er.greedy_rule), ("aucune_batterie", lambda s: np.zeros(er.T))):
        p = fn(sc)
        for v in versions:
            obj = float(er.penalized(p, sc, v))
            rows.append({"algo": name, "version": v, "seed": scn["i"], "i": scn["i"], "revente": sell,
                         "ecriture": "centree", "budget": 0, "n_evals": 0, "best_f": obj, "objectif": obj,
                         "cout": float(er.cost(p, sc, v)), "violation": float(en.violation(p, sc)),
                         "max_violation": float(en.max_violation(p, sc)), "realisable": bool(en.is_feasible(p, sc)),
                         "temps_s": 0.0, "scenario": er.fingerprint(sc), "p": p})
    return rows


# ------------------------------------------------------------------ analyse
def q(x, k):
    return float(np.quantile(np.asarray(x, dtype=float), k))


def analyse(runs, refs, scen, versions, out):
    ref_cost = {("A", i): c for i, c in zip(refs.i, refs.lp_cost)}
    if "B" in versions:
        ref_cost.update({("B", i): c for i, c in zip(refs.i, refs.slsqp_cost)})
    main_all = runs[runs.revente == er.SELL_PRICE].copy()
    main_all["ref"] = [ref_cost[(v, i)] for v, i in zip(main_all.version, main_all.i)]
    main_all["ecart_relatif"] = (main_all.objectif - main_all.ref) / main_all.ref.abs()
    main = main_all[main_all.ecriture == "centree"]

    def gaps(algo, v):
        d = main[(main.algo == algo) & (main.version == v)].sort_values("i")
        return d.ecart_relatif.to_numpy(), d.i.to_numpy()

    fam = []
    for a, b, v in MAIN_FAMILY:
        if v not in versions:
            continue
        xa, sa = gaps(a, v)
        xb, sb = gaps(b, v)
        assert np.array_equal(sa, sb)
        w = wilcoxon_paired(xa, xb)
        fam.append({"donnees": LABEL, "test": f"{a} vs {b}, version {v}", "a": a, "b": b, "version": v,
                    "n": w["n"], "n_non_egaux": w["n_nonzero"], "p_brute": w["p"],
                    "r_signe_a_moins_b": w["rank_biserial"], "mediane_diff_a_moins_b": w["median_diff"],
                    "scenarios_gagnes_a": int(np.sum(xa < xb)), "scenarios_gagnes_b": int(np.sum(xb < xa)),
                    "egalites": int(np.sum(xa == xb))})
    fam = pd.DataFrame(fam)
    fam["p_holm_4"] = holm(fam.p_brute.to_numpy())
    fam["significatif_0_05"] = fam.p_holm_4 < 0.05
    fam["sens"] = np.where(fam.r_signe_a_moins_b < 0, "a meilleur (écart plus petit)",
                           np.where(fam.r_signe_a_moins_b > 0, "b meilleur", "aucun"))
    fam.to_csv(out / "famille_principale.csv", index=False)

    summ = []
    for v in versions:
        for a in ALGOS:
            x, _ = gaps(a, v)
            d = main[(main.algo == a) & (main.version == v)]
            summ.append({"donnees": LABEL, "version": v, "algo": a, "n": len(x),
                         "mediane": float(np.median(x)), "q1": q(x, .25), "q3": q(x, .75),
                         "min": float(np.min(x)), "max": float(np.max(x)), "moyenne": float(np.mean(x)),
                         "non_realisables": int((~d.realisable).sum()),
                         "violation_max_kwh": float(d.max_violation.max()),
                         "cout_median_DH": float(d.cout.median()),
                         "temps_median_s": float(d.temps_s.median())})
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "ecarts_resume.csv", index=False)
    summ[["donnees", "version", "algo", "n", "non_realisables", "violation_max_kwh"]].to_csv(
        out / "non_realisables.csv", index=False)

    # saison (exploratoire)
    seas = dict(zip(scen.i, scen.saison))
    m2 = main.assign(saison=main.i.map(seas))
    by_season = (m2.groupby(["version", "algo", "saison"]).ecart_relatif
                 .agg(n="size", mediane="median", q1=lambda x: q(x, .25), q3=lambda x: q(x, .75), max="max")
                 .reset_index())
    by_season.insert(0, "donnees", LABEL)
    by_season.to_csv(out / "ecarts_par_saison.csv", index=False)

    # tests exploratoires
    expl = []
    for v in versions:
        for a, b in [("GWO", "RS"), ("PSO", "RS"), ("GWO", "regle_gloutonne"), ("PSO", "regle_gloutonne"),
                     ("GWO+controleur", "regle_gloutonne"), ("regle_gloutonne", "aucune_batterie"),
                     ("RS", "aucune_batterie")]:
            xa, _ = gaps(a, v)
            xb, _ = gaps(b, v)
            w = wilcoxon_paired(xa, xb)
            expl.append({"donnees": LABEL, "statut": "exploratoire", "test": f"{a} vs {b}, version {v}",
                         "p_brute": w["p"], "r_signe_a_moins_b": w["rank_biserial"],
                         "mediane_diff_a_moins_b": w["median_diff"],
                         "scenarios_gagnes_a": int(np.sum(xa < xb)), "scenarios_gagnes_b": int(np.sum(xb < xa))})

    bias = []
    for a in ("GWO", "PSO"):
        c = main_all[(main_all.algo == a) & (main_all.version == "A") & (main_all.ecriture == "centree")].sort_values("i")
        d = main_all[(main_all.algo == a) & (main_all.version == "A") & (main_all.ecriture == "decalee")].sort_values("i")
        if d.empty:
            continue
        assert np.array_equal(c.i.to_numpy(), d.i.to_numpy())
        diff = d.ecart_relatif.to_numpy() - c.ecart_relatif.to_numpy()
        w = wilcoxon_paired(d.ecart_relatif.to_numpy(), c.ecart_relatif.to_numpy())
        bias.append({"donnees": LABEL, "statut": "exploratoire", "algo": a, "n": len(diff),
                     "mediane_ecart_centree": float(c.ecart_relatif.median()),
                     "q1_centree": q(c.ecart_relatif, .25), "q3_centree": q(c.ecart_relatif, .75),
                     "mediane_ecart_decalee": float(d.ecart_relatif.median()),
                     "q1_decalee": q(d.ecart_relatif, .25), "q3_decalee": q(d.ecart_relatif, .75),
                     "mediane_diff_decalee_moins_centree": float(np.median(diff)),
                     "scenarios_pire_decalee": int(np.sum(diff > 0)), "scenarios_meilleur_decalee": int(np.sum(diff < 0)),
                     "non_realisables_centree": int((~c.realisable).sum()),
                     "non_realisables_decalee": int((~d.realisable).sum()),
                     "p_brute": w["p"], "r_signe_decalee_moins_centree": w["rank_biserial"]})
        expl.append({"donnees": LABEL, "statut": "exploratoire", "test": f"biais {a} : décalée vs centrée, version A",
                     "p_brute": w["p"], "r_signe_a_moins_b": w["rank_biserial"],
                     "mediane_diff_a_moins_b": float(np.median(diff)),
                     "scenarios_gagnes_a": int(np.sum(diff < 0)), "scenarios_gagnes_b": int(np.sum(diff > 0))})
    bias = pd.DataFrame(bias)
    bias.to_csv(out / "biais_origine.csv", index=False)
    expl = pd.DataFrame(expl)
    expl["p_holm_exploratoire"] = holm(expl.p_brute.to_numpy())
    expl.to_csv(out / "tests_exploratoires.csv", index=False)
    return main_all, fam, summ, by_season, bias, expl


def sensitivity(runs, sens_refs, out):
    """Sensibilité au prix de revente (version A) : écarts à linprog du même prix."""
    rows = []
    s = runs[(runs.version == "A") & (runs.ecriture == "centree")]
    refmap = {(r["revente"], r["i"]): r["lp_cost"] for r in sens_refs}
    for sell in (0.0, er.SELL_PRICE, 0.21):
        d = s[s.revente == sell]
        for a in ("GWO", "PSO", "regle_gloutonne", "aucune_batterie"):
            x = d[d.algo == a].sort_values("i")
            if x.empty:
                continue
            ref = np.array([refmap[(sell, i)] for i in x.i])
            g = (x.objectif.to_numpy() - ref) / np.abs(ref)
            rows.append({"donnees": LABEL, "statut": "exploratoire", "revente_DH_kWh": sell, "algo": a,
                         "n": len(g), "mediane_ecart": float(np.median(g)), "q1": q(g, .25), "q3": q(g, .75),
                         "max_ecart": float(g.max()), "non_realisables": int((~x.realisable).sum()),
                         "cout_lp_median_DH": float(np.median(ref)),
                         "cout_median_DH": float(x.cout.median())})
    df = pd.DataFrame(rows)
    df.to_csv(out / "sensibilite_revente.csv", index=False)
    return df


# ------------------------------------------------------------------ figures
COLORS = {"GWO": "#1f77b4", "GWO+controleur": "#9467bd", "PSO": "#ff7f0e", "RS": "#7f7f7f",
          "regle_gloutonne": "#2ca02c", "aucune_batterie": "#8c564b", "linprog": "#000000"}


def fig_boxes(main, versions, out, label):
    m = main[main.ecriture == "centree"]
    fig, axes = plt.subplots(1, len(versions), figsize=(6.5 * len(versions), 4.8), squeeze=False)
    for ax, v in zip(axes[0], versions):
        data = [m[(m.algo == a) & (m.version == v)].sort_values("i").ecart_relatif.to_numpy() * 100 for a in ALGOS]
        ax.boxplot(data, showfliers=True)
        ax.set_xticks(range(1, len(ALGOS) + 1), ALGOS, rotation=30, ha="right")
        ax.set_yscale("symlog", linthresh=0.1)
        ax.axhline(0, color="k", lw=0.8)
        ref = "linprog (optimum exact)" if v == "A" else "SLSQP (optimum local)"
        ax.set_title(f"Version {v} – écart relatif à {ref}")
        ax.set_ylabel("écart relatif (%) – échelle symlog")
        ax.grid(alpha=.3, axis="y")
    fig.suptitle(f"{label}\nbatterie de quartier, {m.i.nunique()} journées réelles", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "ecarts_boites.png", dpi=140)
    plt.close(fig)


def fig_profiles(main, refs, scenarios, scen_df, out, label):
    picks = []
    for s, name in (("JJA", "été"), ("DJF", "hiver")):
        cand = scen_df[scen_df.saison == s].i.tolist()
        if cand:
            picks.append((cand[0], name))
    if not picks:
        return
    fig, axes = plt.subplots(3, len(picks), figsize=(7.5 * len(picks), 9), sharex=True, squeeze=False)
    h = np.arange(er.T + 1)

    def st(v):
        return np.append(v, v[-1])

    for col, (i, name) in enumerate(picks):
        scn = scenarios[i]
        sc = _sc(scn)
        r = refs[refs.i == i].iloc[0]
        sel = main[(main.i == i) & (main.version == "A") & (main.ecriture == "centree")]
        sols = {"linprog": r.p_lp}
        for a in ("regle_gloutonne", "GWO", "PSO"):
            sols[a] = sel[sel.algo == a].iloc[0].p
        ax = axes[0, col]
        ax.step(h, st(sc.load), where="post", label="charge (100 foyers LCL)")
        ax.step(h, st(sc.solar), where="post", label="PV 120 kWc (PVGIS)")
        ax.set_ylabel("kW")
        ax.set_title(f"{name} : {scn['date']} (scénario {i})")
        ax.legend(fontsize=8)
        for nm, p in sols.items():
            c = er.penalized(p, sc, "A")
            axes[1, col].step(h, st(p), where="post", color=COLORS[nm], label=f"{nm} ({c:.1f} DH)")
            axes[2, col].plot(h, np.concatenate([[sc.e0], en.soc(p, sc)]), "o-", ms=3, color=COLORS[nm], label=nm)
        axes[1, col].axhline(0, color="k", lw=.6)
        axes[1, col].set_ylabel("puissance batterie p_t (kW) ; > 0 charge")
        axes[1, col].legend(fontsize=8)
        for y in (sc.e_min, sc.e_max, sc.e0):
            axes[2, col].axhline(y, color="grey", ls="--", lw=.7)
        axes[2, col].set_ylabel("niveau E_t (kWh)")
        axes[2, col].set_xlabel("heure locale")
        axes[2, col].legend(fontsize=8)
    fig.suptitle(f"{label}\nversion A : linprog, règle gloutonne, GWO, PSO", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "profils_ete_hiver.png", dpi=140)
    plt.close(fig)


def fig_bias(main, out, label):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, a in zip(axes, ("GWO", "PSO")):
        c = main[(main.algo == a) & (main.version == "A") & (main.ecriture == "centree")].sort_values("i")
        d = main[(main.algo == a) & (main.version == "A") & (main.ecriture == "decalee")].sort_values("i")
        if d.empty:
            continue
        x, y = c.ecart_relatif.to_numpy() * 100, d.ecart_relatif.to_numpy() * 100
        for xi, yi in zip(x, y):
            ax.plot([0, 1], [xi, yi], color="grey", alpha=.4, lw=.8)
        ax.boxplot([x, y], positions=[0, 1], widths=.3, showfliers=False)
        ax.set_xticks([0, 1], ["centrée\np in [-50, 50]", "décalée\nu = p + 20 in [-30, 70]"])
        ax.set_yscale("symlog", linthresh=0.1)
        ax.set_title(f"{a} – version A")
        ax.set_ylabel("écart relatif à linprog (%) – symlog")
        ax.grid(alpha=.3, axis="y")
    fig.suptitle(f"{label}\ntest du biais vers l'origine (exploratoire)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "biais_origine.png", dpi=140)
    plt.close(fig)


# ------------------------------------------------------------------ attribution (CC BY 4.0, PVGIS)
ATTRIBUTION = """# Attribution des données – DONNÉES RÉELLES OUVERTES (PVGIS, LCL) + HYPOTHÈSES

Fichier écrit par `experiments/run_energy_real.py` (fonction `write_attribution`). Les fichiers de ce
dossier (et de `quick/`) contiennent des données DÉRIVÉES de deux sources ouvertes, listées ci-dessous.

## 1. Consommation : « SmartMeter Energy Consumption Data in London Households »
- Producteur : UK Power Networks (projet Low Carbon London) ; diffusion : London Datastore.
- Adresse : https://data.london.gov.uk/dataset/smartmeter-energy-use-data-in-london-households
- Licence : Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/
- Sous-ensemble utilisé : parties `LCL-June2015v2_0` à `_9` de l'archive « Partitioned LCL Data.zip »
  (274 foyers, tarif « Std », 2011-2014, kWh par demi-heure, horodatages GMT/UTC).
- Modifications apportées (par ce dépôt, pas par UK Power Networks) :
  - nettoyage : relevés hors grille de 30 min et valeurs « Null » écartés, doublons retirés ;
  - conversion d'unités : somme des deux kWh demi-horaires d'une heure = kW moyen horaire ;
  - conversion de fuseau : UTC vers Europe/London ; journées locales de 24 h complètes seulement
    (jours de changement d'heure exclus) ;
  - agrégation : somme de 100 foyers tirés au hasard (graine fixée) pour chaque journée ;
  - les journées ainsi construites sont associées à du solaire de Casablanca : c'est un quartier
    SIMULÉ, pas un quartier réel.
- Fichiers contenant des données dérivées de cette source :
  - `scenarios_profils.csv` : charge horaire (kW) des 30 quartiers simulés ;
  - `scenarios.csv` : identifiants LCL des foyers tirés (colonne `foyers`), énergies journalières
    agrégées, surplus, charge maximale ;
  - `solutions.csv`, `runs_par_scenario.csv`, `references.csv`, `sensibilite_*.csv`, `ecarts_*.csv`,
    `famille_principale.csv`, `tests_exploratoires.csv`, `biais_origine.csv`, `non_realisables.csv` :
    résultats calculés sur ces profils (puissances de batterie, coûts, écarts) ;
  - `profils_ete_hiver.png` (courbes de charge), `ecarts_boites.png`, `biais_origine.png` ;
  - les fichiers correspondants de `quick/`.

## 2. Solaire : PVGIS 5.3 (Commission européenne, Joint Research Centre)
- Source : Photovoltaic Geographic Information System (PVGIS) of the European Commission Joint Research Centre,
  https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis_en
- Adresse de l'outil : https://re.jrc.ec.europa.eu/api/v5_3/seriescalc (Casablanca 33,5883 N ; 7,6114 W,
  PVGIS-SARAH3, 2011-2014, 1 kWc, c-Si, pose libre, angles optimaux 32° / azimut 3°, pertes 14 %).
  ESTIMATIONS SATELLITAIRES, pas des mesures.
- Conditions d'utilisation (vérifiées sur la page officielle du JRC,
  https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis/general-information/usage-conditions-data-protection_en) :
  « The information provided by PVGIS is free and there are no restrictions on its use » ; il est demandé
  de citer la source. Mention : « Data and calculations based on PVGIS – © European Union, Joint Research
  Centre ». La Commission n'est pas responsable de l'usage fait de ces données et ne cautionne pas ce travail.
- Modifications apportées : W pour 1 kWc convertis en kW par kWc ; valeur horaire rangée à l'heure UTC
  de début (HYPOTHÈSE) ; conversion UTC vers Africa/Casablanca (base IANA) ; journées locales de 24 h
  seulement ; mise à l'échelle linéaire à 120 kWc.
- Fichiers contenant des données dérivées : `scenarios_profils.csv` (PV horaire, kW), `scenarios.csv`
  (production et surplus journaliers), `profils_ete_hiver.png`, et tous les résultats calculés sur ces
  profils (liste ci-dessus), y compris `quick/`.

Les données brutes ne sont pas versionnées (`data/` est exclu) ; `scripts/fetch_energy_data.py` les
retélécharge et affiche leurs sha256.
"""


def write_attribution(out: Path) -> Path:
    """Écrit (ou réécrit à l'identique) ATTRIBUTION.md ; ne touche à aucun CSV."""
    path = out / "ATTRIBUTION.md"
    if not path.exists() or path.read_text() != ATTRIBUTION:
        path.write_text(ATTRIBUTION)
    return path


# ------------------------------------------------------------------ principal
def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--versions", default="AB", choices=["AB", "A"])
    ap.add_argument("--n-scenarios", type=int, default=30)
    args = ap.parse_args()
    versions = tuple(args.versions)
    if args.n_scenarios < 10:
        raise SystemExit("jamais moins de 10 scénarios")
    t_all = time.perf_counter()

    # scénarios du plan
    t0 = time.perf_counter()
    load, pv, _ = er.load_all()
    days = er.plan_scenarios(load, pv)
    t_data = time.perf_counter() - t0
    if args.quick:
        idx, budget, out = [0, 1, 2], 2000, ROOT / "results" / "energy_real" / "quick"
    else:
        idx, budget, out = list(range(args.n_scenarios)), er.BUDGET, ROOT / "results" / "energy_real"
    reduced = (not args.quick) and (versions != ("A", "B") or len(idx) < 30)
    label = LABEL + (" – MODE QUICK (3 scénarios, budget 2000)" if args.quick else "") \
        + (" – PROTOCOLE RÉDUIT" if reduced else "")
    out.mkdir(parents=True, exist_ok=True)

    scenarios = {}
    srows, prows = [], []
    for i, d in enumerate(days):
        sc = er.make_problem(d.load, d.solar, seed=i)
        scenarios[i] = {"i": i, "date": str(d.date), "load": d.load, "solar": d.solar}
        net = sc.net
        srows.append({"donnees": LABEL, "i": i, "date": str(d.date), "saison": str(er.season([d.date])[0]),
                      "jour_semaine": pd.Timestamp(d.date).day_name(), "n_foyers": len(d.households),
                      "conso_kWh": float(d.load.sum()), "pv_kWh": float(d.solar.sum()),
                      "surplus_kWh": float(np.maximum(-net, 0).sum()),
                      "demande_nette_kWh": float(np.maximum(net, 0).sum()),
                      "heures_surplus": int((net < 0).sum()), "charge_max_kW": float(d.load.max()),
                      "pv_max_kW": float(d.solar.max()), "empreinte": er.fingerprint(sc),
                      "dans_ce_run": i in idx, "foyers": " ".join(map(str, d.households))})
        for kind, arr in (("charge_kW", d.load), ("pv_kW", d.solar)):
            prows.append({"donnees": LABEL, "i": i, "date": str(d.date), "serie": kind,
                          **{f"h{t}": float(arr[t]) for t in range(er.T)}})
    scen_df = pd.DataFrame(srows)
    scen_df.to_csv(out / "scenarios.csv", index=False)
    pd.DataFrame(prows).to_csv(out / "scenarios_profils.csv", index=False)
    scen_df = scen_df[scen_df.dans_ce_run].reset_index(drop=True)
    print(f"[energie_reelle] données et scénarios : {t_data:.1f} s ; scénarios {idx}", flush=True)

    sel = [scenarios[i] for i in idx]
    tasks = [(a, v, s, budget, False, er.SELL_PRICE) for v in versions for a in er.ALGOS_STOCH for s in sel]
    tasks += [(a, "A", s, budget, True, er.SELL_PRICE) for a in ("GWO", "PSO") for s in sel]
    tasks += [(a, "A", s, budget, False, sell) for sell in SELL_SENS for a in ("GWO", "PSO") for s in sel]
    t1 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        fut_refs = [ex.submit(ref_task, (s, versions)) for s in sel]
        res = list(ex.map(algo_task, tasks, chunksize=1))
        refs = [f.result() for f in fut_refs]
    t_runs = time.perf_counter() - t1
    print(f"[energie_reelle] {len(tasks)} runs + {len(sel)} références en {t_runs:.1f} s", flush=True)

    sens_refs = []
    for s in sel:
        res += deterministic_rows(s, versions)
        for sell in SELL_SENS:
            res += deterministic_rows(s, ("A",), sell)
        for sell in (0.0, er.SELL_PRICE, 0.21):
            sc = _sc(s, sell)
            sens_refs.append({"donnees": LABEL, "revente": sell, "i": s["i"], "lp_cost": er.solve_lp(sc).cost})
    runs = pd.DataFrame(res)
    refs = pd.DataFrame(refs)
    # scénarios identiques entre algorithmes (même prix de revente)
    fp = runs.groupby(["i", "revente"]).scenario.nunique()
    assert (fp == 1).all(), "scénario différent entre algorithmes"
    base = runs[runs.revente == er.SELL_PRICE]
    assert all(refs.set_index("i").scenario[i] == base[base.i == i].scenario.iloc[0] for i in idx)
    assert all(refs.set_index("i").scenario[i] == scen_df.set_index("i").empreinte[i] for i in idx)

    main_runs, fam, summ, by_season, bias, expl = analyse(runs, refs, scen_df, versions, out)
    sens = sensitivity(runs, sens_refs, out)
    pd.DataFrame(sens_refs).to_csv(out / "sensibilite_references_lp.csv", index=False)

    cols = [c for c in runs.columns if c != "p"]
    r_out = runs[cols].copy()
    r_out.insert(0, "donnees", LABEL)
    r_out.to_csv(out / "runs_par_scenario.csv", index=False)
    pcols = pd.DataFrame(np.vstack(runs.p.to_numpy()), columns=[f"p{t}" for t in range(er.T)])
    sol = pd.concat([runs[["algo", "version", "ecriture", "revente", "i"]].reset_index(drop=True), pcols], axis=1)
    sol.insert(0, "donnees", LABEL)
    sol.to_csv(out / "solutions.csv", index=False)
    ref_out = refs[[c for c in refs.columns if not c.startswith("p_")]].copy()
    ref_out.insert(0, "donnees", LABEL)
    ref_out.to_csv(out / "references.csv", index=False)

    write_attribution(ROOT / "results" / "energy_real")
    fig_boxes(main_runs, versions, out, label)
    fig_profiles(main_runs, refs, scenarios, scen_df, out, label)
    fig_bias(main_runs, out, label)

    t_total = time.perf_counter() - t_all
    m = main_runs[main_runs.ecriture == "centree"]
    dur = pd.DataFrame(
        [{"donnees": LABEL, "etape": "chargement_donnees_et_scenarios", "secondes": t_data, "workers": 1},
         {"donnees": LABEL, "etape": "runs_et_references_parallele", "secondes": t_runs, "workers": args.workers},
         {"donnees": LABEL, "etape": "total", "secondes": t_total, "workers": args.workers}]
        + [{"donnees": LABEL, "etape": f"temps_median_run_{a}_{v}", "workers": 1,
            "secondes": float(m[(m.algo == a) & (m.version == v)].temps_s.median())}
           for v in versions for a in er.ALGOS_STOCH]
        + [{"donnees": LABEL, "etape": "temps_median_linprog", "workers": 1, "secondes": float(refs.temps_lp_s.median())}]
        + ([{"donnees": LABEL, "etape": "temps_median_slsqp_4_demarrages", "workers": 1,
             "secondes": float(refs.temps_slsqp_s.median())}] if "B" in versions else []))
    dur.to_csv(out / "durees.csv", index=False)
    shas = pd.DataFrame([{"donnees": LABEL, "fichier": f"loupgris/{n}.py", "sha256": sha(ROOT / "loupgris" / f"{n}.py")}
                         for n in ("controller", "fuzzy", "hmm", "gwo", "baselines", "stats", "energy", "energy_real")])
    shas.to_csv(out / "empreintes_code.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n=== Scénarios")
    print(scen_df.drop(columns=["donnees", "foyers", "empreinte"]).to_string(index=False))
    print("\n=== Famille principale (Holm 4)" + (" – QUICK, non confirmatoire" if args.quick else ""))
    print(fam.drop(columns=["donnees"]).to_string(index=False))
    print("\n=== Écarts relatifs")
    print(summ.drop(columns=["donnees"]).to_string(index=False))
    print("\n=== Par saison")
    print(by_season.drop(columns=["donnees"]).to_string(index=False))
    print("\n=== Biais (exploratoire)")
    print(bias.drop(columns=["donnees"]).T.to_string())
    print("\n=== Sensibilité au prix de revente (version A)")
    print(sens.drop(columns=["donnees"]).to_string(index=False))
    print("\n=== Tests exploratoires")
    print(expl.drop(columns=["donnees"]).to_string(index=False))
    print("\n=== Références")
    print(ref_out.drop(columns=["donnees"]).describe().T.to_string())
    print(dur.to_string(index=False))
    print(f"durée totale {t_total:.1f} s")


if __name__ == "__main__":
    main()
