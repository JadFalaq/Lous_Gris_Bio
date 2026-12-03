"""Module supervisé : prédiction du pas suivant sur les loups d'Alberta (Latham).

Données réelles : Movebank « Latham Alberta Wolves », doi:10.5441/001/1.7vr1k987
(CC0). Les résultats décrivent ces 12 loups ; ils ne se généralisent pas.

Usage :
    .venv/bin/python experiments/run_supervised.py --quick   # contrôle rapide
    .venv/bin/python experiments/run_supervised.py           # protocole complet

Sorties : results/supervised/ (mode complet) ou results/supervised/quick/.
Le protocole (budgets, hyperparamètres, purge, blocs) est fixé dans
loupgris/models.py AVANT toute exécution sur le test ; seul le budget GWO, le
nombre de rééchantillonnages bootstrap et le nombre de répétitions
biais-variance diffèrent en --quick.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loupgris.data import (CLEANING_STEPS, SHORT_STEP_M, interval_report, load_latham,  # noqa: E402
                           make_steps, steps_report)
from loupgris.models import (BASELINES, BLOCK_LEN, FEATURES, GWO_BUDGET_FULL,  # noqa: E402
                             GWO_BUDGET_QUICK, HIGHER_IS_BETTER, METRIC_NAMES, MODEL_LABELS,
                             MODEL_PARAMS, MODELS, PURGE_H, TARGETS, TRAIN_FRAC, WINDOW, GWOMLP,
                             Prep, bias_variance, block_bootstrap_indices, build_samples,
                             fit_predict, lowo_splits, metrics, sklearn_mlp_vector,
                             subset_out, temporal_split)

DATA = ROOT / "data" / "Latham Alberta Wolves.csv"
ANALYSES = {"tous": None, "dop6": 6.0}       # analyse principale, sensibilité DOP <= 6
CFG = {
    "full": {"gwo_budget": GWO_BUDGET_FULL, "n_boot": 1000, "n_bv": 30,
             "out": ROOT / "results" / "supervised"},
    "quick": {"gwo_budget": GWO_BUDGET_QUICK, "n_boot": 200, "n_bv": 4,
              "out": ROOT / "results" / "supervised" / "quick"},
}

_S: dict[str, pd.DataFrame] = {}


def _init_worker():
    warnings.filterwarnings("ignore")
    df = load_latham(DATA)
    for name, dop in ANALYSES.items():
        _S[name] = build_samples(make_steps(df, max_dop=dop))


def _split(analysis, split, fold):
    S = _S[analysis]
    if split == "temporel":
        return temporal_split(S)
    for w, tr, te in lowo_splits(S):
        if w == fold:
            return tr, te
    raise KeyError(fold)


def _task_of(target):
    return {"sursaut": "binary", "classe3": "multi", "logv": "reg"}[target]


def _train_objective(model, target, prep, train, out):
    """Objectif d'entraînement (même formule pour les deux MLP)."""
    hp = MODEL_PARAMS["mlp"]
    if model == "mlp_gwo":
        return float(out["model"].train_loss_)
    if model != "mlp_grad":
        return np.nan
    y = prep.y(train, target)
    if target == "logv":
        y = (y - prep.y_mean_) / prep.y_std_
    g = GWOMLP(_task_of(target), hp["hidden"], hp["alpha"])
    return float(g.make_objective(prep.X(train), y)(sklearn_mlp_vector(out["model"])))


def fit_task(args):
    analysis, split, fold, target, model, seed, budget = args
    S = _S[analysis]
    tr, te = _split(analysis, split, fold)
    train, test = S.iloc[tr], S.iloc[te]
    prep = Prep().fit(train)
    t0 = time.perf_counter()
    out = fit_predict(model, target, train, test, prep, seed=seed, gwo_budget=budget)
    dur = time.perf_counter() - t0
    res = {"key": (analysis, split, fold, target, model), "test_idx": te, "y": prep.y(test, target),
           "out": subset_out(out, np.arange(len(te))), "time_s": dur,
           "train_obj": _train_objective(model, target, prep, train, out),
           "n_train": len(tr), "q80": prep.q80_, "tertiles": prep.tertiles_}
    if model == "mlp_gwo":
        h = out["model"].history_
        res["history"] = h[np.unique(np.linspace(0, len(h) - 1, 200).astype(int))]
        res["n_evals"] = out["model"].n_evals_
    if model == "mlp_grad":
        res["n_iter"] = int(out["model"].n_iter_)
    return res


def bv_task(args):
    """Une répétition de la décomposition biais-variance (découpage temporel, 'tous')."""
    target, model, source, b, budget = args
    S = _S["tous"]
    tr, te = temporal_split(S)
    train, test = S.iloc[tr], S.iloc[te]
    prep0 = Prep().fit(train)
    if source == "bootstrap":
        rng = np.random.default_rng(10_000 + b)
        idx = block_bootstrap_indices(train["wolf_id"].to_numpy(), BLOCK_LEN, rng)
        train_b = train.iloc[idx]
    else:
        train_b = train
    prep = Prep().fit(train_b)
    prep.q80_, prep.tertiles_ = prep0.q80_, prep0.tertiles_   # cibles fixes
    out = fit_predict(model, target, train_b, test, prep, seed=b, gwo_budget=budget)
    if target == "sursaut":
        f = out["score"] if model != "persistance" else out["label"].astype(float)
    elif target == "classe3":
        f = out["proba"]
    else:
        f = out["pred"]
    return (target, model, source, b), np.asarray(f, float)


def boot_task(args):
    """Métriques ponctuelles + bootstrap par blocs appariés pour (analyse, découpage, cible)."""
    analysis, split, target, preds, n_boot = args
    groups = preds["groups"]
    y = preds["y"]
    names = METRIC_NAMES[target]
    point = {m: metrics(target, y, preds["out"][m]) for m in MODELS}
    B = np.full((n_boot, len(MODELS), len(names)), np.nan)
    # LOWO : bootstrap complémentaire PAR LOUPS (on tire 12 loups avec remise),
    # qui inclut la variabilité entre individus ; le bootstrap par blocs est
    # stratifié par loup et conditionne donc sur ces 12 loups.
    wolves = pd.unique(groups)
    pos = {w: np.flatnonzero(groups == w) for w in wolves}
    BW = np.full_like(B, np.nan)
    for b in range(n_boot):
        rng = np.random.default_rng(b)
        idx = block_bootstrap_indices(groups, BLOCK_LEN, rng)
        idw = None
        if split == "lowo":
            rw = np.random.default_rng(100_000 + b)
            idw = np.concatenate([pos[w] for w in rw.choice(wolves, size=len(wolves), replace=True)])
        for i, m in enumerate(MODELS):
            r = metrics(target, y[idx], subset_out(preds["out"][m], idx))
            B[b, i] = [r[k] for k in names]
            if idw is not None:
                r = metrics(target, y[idw], subset_out(preds["out"][m], idw))
                BW[b, i] = [r[k] for k in names]
    rows = []
    for i, m in enumerate(MODELS):
        for j, k in enumerate(names):
            row = {"analyse": analysis, "decoupage": split, "cible": target, "modele": m, "metrique": k,
                   "valeur": point[m][k], "ic_bas": np.nanpercentile(B[:, i, j], 2.5),
                   "ic_haut": np.nanpercentile(B[:, i, j], 97.5), "n_test": len(y)}
            for bl in BASELINES:
                ib = MODELS.index(bl)
                d = B[:, i, j] - B[:, ib, j]
                row[f"diff_vs_{bl}"] = point[m][k] - point[bl][k]
                row[f"diff_vs_{bl}_ic_bas"] = np.nanpercentile(d, 2.5)
                row[f"diff_vs_{bl}_ic_haut"] = np.nanpercentile(d, 97.5)
                dw = BW[:, i, j] - BW[:, ib, j]
                row[f"diff_vs_{bl}_ic_loups_bas"] = np.nanpercentile(dw, 2.5) if split == "lowo" else np.nan
                row[f"diff_vs_{bl}_ic_loups_haut"] = np.nanpercentile(dw, 97.5) if split == "lowo" else np.nan
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
def describe_data(out: Path):
    df = load_latham(DATA)
    rep = df.attrs["cleaning"].reset_index()
    tot = rep.drop(columns="wolf_id").sum()
    rep = pd.concat([rep, pd.DataFrame([{"wolf_id": "TOTAL", **tot.to_dict()}])], ignore_index=True)
    rep.to_csv(out / "nettoyage.csv", index=False)

    iv = interval_report(df)
    iv.to_csv(out / "frequence_releves.csv", index=False)

    rows = []
    for name, dop in ANALYSES.items():
        st = make_steps(df, max_dop=dop)
        r = steps_report(df if dop is None else df[df["dop"] <= dop], st)
        S = build_samples(st)
        tr, te = temporal_split(S)
        r["n_echantillons"] = S.groupby("wolf_id").size().reindex(r["wolf_id"]).fillna(0).astype(int).to_numpy()
        r["n_train_temporel"] = S.iloc[tr].groupby("wolf_id").size().reindex(r["wolf_id"]).fillna(0).astype(int).to_numpy()
        r["n_test_temporel"] = S.iloc[te].groupby("wolf_id").size().reindex(r["wolf_id"]).fillna(0).astype(int).to_numpy()
        r.insert(0, "analyse", name)
        rows.append(r)
    pas = pd.concat(rows, ignore_index=True)
    pas.to_csv(out / "pas_par_loup.csv", index=False)

    # Histogramme des intervalles.
    t = df.groupby("wolf_id")["timestamp"].diff().dt.total_seconds().dropna() / 3600
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(np.clip(t, 0, 12), bins=np.arange(0, 12.25, 0.125), color="#4C72B0")
    ax.axvspan(1.75, 2.25, color="orange", alpha=0.3, label="2 h ± 15 min")
    ax.set_xlabel("intervalle entre relevés consécutifs (h, tronqué à 12)")
    ax.set_ylabel("nombre")
    ax.set_title("Latham Alberta : intervalles entre relevés (12 loups)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "intervalles.png", dpi=120)
    plt.close(fig)
    cls = pd.cut(t, [0, 1.75 - 1e-9, 2.25, 1e9], labels=["< 1 h 45", "2 h ± 15 min", "> 2 h 15"])
    freq = cls.value_counts().rename_axis("classe").reset_index(name="n")
    freq["frac"] = freq["n"] / freq["n"].sum()
    freq.to_csv(out / "intervalles_classes.csv", index=False)

    # Autocorrélation de la log-vitesse sur la partie TRAIN du découpage temporel.
    st = make_steps(df)
    S = build_samples(st)
    tr, _ = temporal_split(S)
    cut = S.iloc[tr].groupby("wolf_id")["t_target_end_h"].max()
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    st["th"] = (st["t_start"] - epoch).dt.total_seconds() / 3600
    st["lv"] = np.log1p(st["speed_m_h"])
    st = st[st["th"] + st["dt_h"] <= st["wolf_id"].map(cut)]
    acf = []
    for L in range(1, 37):
        xs, ys = [], []
        for _, g in st.groupby("wolf_id"):
            th, lv = g["th"].to_numpy(), g["lv"].to_numpy()
            j = np.searchsorted(th, th + 2 * L - 0.25)
            ok = j < len(th)
            ii, jj = np.flatnonzero(ok), j[ok]
            good = np.abs(th[jj] - th[ii] - 2 * L) <= 0.25
            xs.append(lv[ii[good]])
            ys.append(lv[jj[good]])
        x, yv = np.concatenate(xs), np.concatenate(ys)
        acf.append({"decalage_h": 2 * L, "n_paires": len(x), "acf": float(np.corrcoef(x, yv)[0, 1])})
    acf = pd.DataFrame(acf)
    acf.to_csv(out / "acf_logv_train.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(acf["decalage_h"], acf["acf"], width=1.5, color="#4C72B0")
    ax.axvline(PURGE_H, color="red", ls="--", label=f"purge = {PURGE_H:g} h")
    ax.axvline(2 * (WINDOW + 1), color="gray", ls=":", label="fenêtre + horizon (14 h)")
    ax.set_xlabel("décalage (h)")
    ax.set_ylabel("corrélation de ln(1+v)")
    ax.set_title("Autocorrélation de la log-vitesse (partie train, données réelles)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "acf_logv_train.png", dpi=120)
    plt.close(fig)
    return rep, iv, pas, acf


def plot_metrics(res: pd.DataFrame, out: Path, analysis: str):
    tg_metrics = [(t, m) for t in TARGETS for m in METRIC_NAMES[t]]
    fig, axes = plt.subplots(2, len(tg_metrics), figsize=(3.0 * len(tg_metrics), 6.5), squeeze=False)
    colors = dict(zip(MODELS, ["#999999", "#555555", "#4C72B0", "#C44E52", "#55A868"]))
    for r, split in enumerate(["temporel", "lowo"]):
        for c, (t, k) in enumerate(tg_metrics):
            ax = axes[r, c]
            d = res[(res.analyse == analysis) & (res.decoupage == split) & (res.cible == t) & (res.metrique == k)]
            for i, m in enumerate(MODELS):
                row = d[d.modele == m].iloc[0]
                ax.errorbar(i, row.valeur, yerr=[[row.valeur - row.ic_bas], [row.ic_haut - row.valeur]],
                            fmt="o", color=colors[m], capsize=3)
            ax.set_xticks(range(len(MODELS)))
            ax.set_xticklabels(["maj", "pers", "lin", "gwo", "grad"], fontsize=8)
            ax.set_title(f"{t} – {k}\n({split})", fontsize=9)
    fig.suptitle(f"Données réelles Latham, analyse « {analysis} » : métriques test, IC 95 % bootstrap par blocs",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"metriques_{analysis}.png", dpi=120)
    plt.close(fig)


def verdict_table(res: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (a, s, t, k), d in res.groupby(["analyse", "decoupage", "cible", "metrique"], sort=False):
        hib = HIGHER_IS_BETTER[k]
        base = d[d.modele.isin(BASELINES)]
        ref = base.loc[base.valeur.idxmax() if hib else base.valeur.idxmin(), "modele"]
        for _, r in d[~d.modele.isin(BASELINES)].iterrows():
            lo, hi = r[f"diff_vs_{ref}_ic_bas"], r[f"diff_vs_{ref}_ic_haut"]
            gain_lo, gain_hi = (lo, hi) if hib else (-hi, -lo)
            if gain_lo > 0:
                v = "bat la référence"
            elif gain_hi < 0:
                v = "moins bon que la référence"
            else:
                v = "non distinguable (IC contient 0)"
            wlo, whi = r[f"diff_vs_{ref}_ic_loups_bas"], r[f"diff_vs_{ref}_ic_loups_haut"]
            gw_lo, gw_hi = (wlo, whi) if hib else (-whi, -wlo)
            if s != "lowo":
                vw = ""
            elif gw_lo > 0:
                vw = "bat la référence"
            elif gw_hi < 0:
                vw = "moins bon que la référence"
            else:
                vw = "non distinguable (IC contient 0)"
            rows.append({"analyse": a, "decoupage": s, "cible": t, "metrique": k,
                         "reference_naive": ref, "valeur_reference": base.set_index("modele").loc[ref, "valeur"],
                         "modele": r.modele, "valeur_modele": r.valeur,
                         "gain": (r.valeur - base.set_index("modele").loc[ref, "valeur"]) * (1 if hib else -1),
                         "gain_ic_bas": gain_lo, "gain_ic_haut": gain_hi, "verdict": v,
                         "gain_ic_loups_bas": gw_lo, "gain_ic_loups_haut": gw_hi, "verdict_loups": vw})
    return pd.DataFrame(rows)


def build_fit_tasks(samples: dict, gwo_budget: int) -> list:
    """Tâches d'ajustement principales (graine 0) : analyses x (temporel + LOWO) x cibles x modèles."""
    tasks = []
    for a in ANALYSES:
        S = samples[a]
        folds = [("temporel", "all")] + [("lowo", w) for w in pd.unique(S["wolf_id"])]
        for split, fold in folds:
            for tg in TARGETS:
                for m in MODELS:
                    tasks.append((a, split, fold, tg, m, 0, gwo_budget))
    return tasks


def build_bv_tasks(n_bv: int, gwo_budget: int) -> list:
    """Tâches biais-variance : B rééchantillons (tous modèles) + B graines (MLP)."""
    tasks = []
    for tg in TARGETS:
        for m in MODELS:
            for b in range(n_bv):
                tasks.append((tg, m, "bootstrap", b, gwo_budget))
                if m in ("mlp_gwo", "mlp_grad"):
                    tasks.append((tg, m, "graines", b, gwo_budget))
    return tasks


def holm_table(ver: pd.DataFrame) -> pd.DataFrame:
    """Correction de Holm sur les verdicts (EXPLORATOIRES).

    p bilatéral par APPROXIMATION NORMALE à partir de l'IC 95 % percentile du
    bootstrap apparié : se = (haut - bas) / 3.92, z = gain / se. L'IC
    percentile peut être asymétrique : c'est une approximation déclarée.
    Deux familles corrigées séparément : les 96 verdicts « blocs » et les 48
    verdicts « par loups » (LOWO). Seuil familial 5 %.
    """
    from scipy.stats import norm

    def one(gain, lo, hi):
        se = (hi - lo) / 3.92
        z = gain / se
        return z, 2 * norm.sf(np.abs(z))

    def holm(p):
        p = np.asarray(p, float)
        m = len(p)
        o = np.argsort(p)
        adj = np.empty(m)
        run = 0.0
        for r, i in enumerate(o):
            run = max(run, min(1.0, (m - r) * p[i]))
            adj[i] = run
        return adj

    out = ver.copy()
    out["z_approx"], out["p_approx"] = one(out["gain"], out["gain_ic_bas"], out["gain_ic_haut"])
    out["p_holm"] = holm(out["p_approx"])
    out["survit_holm"] = out["p_holm"] < 0.05
    lw = out["decoupage"] == "lowo"
    zl, pl = one(out.loc[lw, "gain"], out.loc[lw, "gain_ic_loups_bas"], out.loc[lw, "gain_ic_loups_haut"])
    out["z_approx_loups"], out["p_approx_loups"] = np.nan, np.nan
    out.loc[lw, "z_approx_loups"], out.loc[lw, "p_approx_loups"] = zl, pl
    out["p_holm_loups"] = np.nan
    out.loc[lw, "p_holm_loups"] = holm(pl)
    out["survit_holm_loups"] = np.where(lw, out["p_holm_loups"] < 0.05, False)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--holm-only", action="store_true",
                    help="relit verdict_references_naives.csv et écrit verdict_holm.csv, sans recalcul")
    args = ap.parse_args()
    cfg = CFG["quick" if args.quick else "full"]
    out = cfg["out"]
    if args.holm_only:
        h = holm_table(pd.read_csv(out / "verdict_references_naives.csv"))
        h.to_csv(out / "verdict_holm.csv", index=False)
        print(h[["analyse", "decoupage", "cible", "metrique", "modele", "gain", "verdict", "p_approx",
                 "p_holm", "survit_holm", "verdict_loups", "p_holm_loups", "survit_holm_loups"]]
              .round(4).to_string(index=False))
        return
    out.mkdir(parents=True, exist_ok=True)
    durations = []
    T0 = time.perf_counter()

    t = time.perf_counter()
    rep, iv, pas, acf = describe_data(out)
    durations.append(("description_donnees", time.perf_counter() - t))
    print("Nettoyage (lignes retirées) :")
    print(rep.to_string(index=False))
    print("\nPas valides par loup :")
    print(pas[["analyse", "wolf_id", "n_releves", "n_pas_valides", "n_segments", "n_echantillons",
               "n_train_temporel", "n_test_temporel"]].to_string(index=False))

    _init_worker()
    # -------------------------------------------------------------------
    # 1. Ajustements principaux (graine 0 pour les MLP)
    tasks = build_fit_tasks(_S, cfg["gwo_budget"])
    t = time.perf_counter()
    with ProcessPoolExecutor(args.workers, initializer=_init_worker) as ex:
        fits = list(ex.map(fit_task, tasks, chunksize=1))
    durations.append(("ajustements_principaux", time.perf_counter() - t))
    print(f"\n{len(fits)} ajustements en {durations[-1][1]:.1f} s")

    # Regroupe les prédictions test (LOWO : concaténation des plis).
    pooled = {}
    fit_rows = []
    for r in fits:
        a, split, fold, tg, m = r["key"]
        key = (a, split, tg)
        P = pooled.setdefault(key, {"idx": {}, "y": {}, "out": {}})
        P["idx"].setdefault(m, []).append(r["test_idx"])
        P["y"].setdefault(m, []).append(r["y"])
        P["out"].setdefault(m, []).append(r["out"])
        fit_rows.append({"analyse": a, "decoupage": split, "pli": fold, "cible": tg, "modele": m,
                         "n_train": r["n_train"], "n_test": len(r["test_idx"]), "duree_s": r["time_s"],
                         "objectif_train": r["train_obj"], "q80_train": r["q80"],
                         "tertile1_train": r["tertiles"][0], "tertile2_train": r["tertiles"][1],
                         "n_evals_gwo": r.get("n_evals", np.nan), "n_iter_adam": r.get("n_iter", np.nan)})
    fit_df = pd.DataFrame(fit_rows)
    fit_df.to_csv(out / "ajustements.csv", index=False)

    boot_args = []
    per_wolf = []
    for (a, split, tg), P in pooled.items():
        S = _S[a]
        idx0 = np.concatenate(P["idx"][MODELS[0]])
        y0 = np.concatenate(P["y"][MODELS[0]])
        outs = {}
        for m in MODELS:
            assert np.array_equal(np.concatenate(P["idx"][m]), idx0)
            assert np.array_equal(np.concatenate(P["y"][m]), y0)
            outs[m] = {k: np.concatenate([o[k] for o in P["out"][m]]) for k in P["out"][m][0]}
        # Ordre (loup, temps) pour le bootstrap par blocs.
        order = np.lexsort((S["t_h"].to_numpy()[idx0], S["wolf_id"].to_numpy()[idx0]))
        groups = S["wolf_id"].to_numpy()[idx0][order]
        preds = {"order": order, "groups": groups, "y": y0[order],
                 "out": {m: subset_out(outs[m], order) for m in MODELS}}
        boot_args.append((a, split, tg, preds, cfg["n_boot"]))
        if split == "lowo":
            for w in pd.unique(groups):
                sel = np.flatnonzero(groups == w)
                for m in MODELS:
                    r = metrics(tg, preds["y"][sel], subset_out(preds["out"][m], sel))
                    for k, v in r.items():
                        per_wolf.append({"analyse": a, "cible": tg, "loup_test": w, "modele": m,
                                         "metrique": k, "valeur": v, "n_test": len(sel)})
    pd.DataFrame(per_wolf).to_csv(out / "lowo_par_loup.csv", index=False)

    t = time.perf_counter()
    with ProcessPoolExecutor(args.workers, initializer=_init_worker) as ex:
        rows = [r for rr in ex.map(boot_task, boot_args, chunksize=1) for r in rr]
    durations.append(("bootstrap_par_blocs", time.perf_counter() - t))
    res = pd.DataFrame(rows)
    res.to_csv(out / "metriques.csv", index=False)
    ver = verdict_table(res)
    ver.to_csv(out / "verdict_references_naives.csv", index=False)
    holm_table(ver).to_csv(out / "verdict_holm.csv", index=False)
    for a in ANALYSES:
        plot_metrics(res, out, a)

    # -------------------------------------------------------------------
    # 2. Biais-variance (découpage temporel, analyse principale)
    bv_tasks = build_bv_tasks(cfg["n_bv"], cfg["gwo_budget"])
    t = time.perf_counter()
    with ProcessPoolExecutor(args.workers, initializer=_init_worker) as ex:
        bv_res = list(ex.map(bv_task, bv_tasks, chunksize=1))
    durations.append(("biais_variance", time.perf_counter() - t))
    S = _S["tous"]
    tr, te = temporal_split(S)
    prep0 = Prep().fit(S.iloc[tr])
    coll = {}
    for (tg, m, src, b), f in bv_res:
        coll.setdefault((tg, m, src), []).append(f)
    bv_rows = []
    for (tg, m, src), L in coll.items():
        yv = prep0.y(S.iloc[te], tg)
        if tg == "classe3":
            yv = np.eye(3)[yv]
        r = bias_variance(np.stack(L), yv)
        bv_rows.append({"cible": tg, "modele": m, "source": src, "B": len(L), **r})
    bv = pd.DataFrame(bv_rows)
    bv.to_csv(out / "biais_variance.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, tg in zip(axes, TARGETS):
        d = bv[(bv.cible == tg) & (bv.source == "bootstrap")].set_index("modele").loc[list(MODELS)]
        x = np.arange(len(MODELS))
        ax.bar(x, d["biais2_bruit"], color="#4C72B0", label="biais² + bruit")
        ax.bar(x, d["variance"], bottom=d["biais2_bruit"], color="#C44E52", label="variance")
        ax.set_xticks(x)
        ax.set_xticklabels(["maj", "pers", "lin", "gwo", "grad"])
        ax.set_title({"sursaut": "sursaut (Brier)", "classe3": "3 classes (Brier multi)",
                      "logv": "log-vitesse (EQM)"}[tg])
    axes[0].legend()
    fig.suptitle(f"Biais-variance, découpage temporel, B = {cfg['n_bv']} rééchantillons par blocs du train "
                 "(données réelles Latham)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "biais_variance.png", dpi=120)
    plt.close(fig)

    # Convergence du MLP-GWO (découpage temporel, analyse principale).
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, tg in zip(axes, TARGETS):
        r = [x for x in fits if x["key"] == ("tous", "temporel", "all", tg, "mlp_gwo")][0]
        g = [x for x in fits if x["key"] == ("tous", "temporel", "all", tg, "mlp_grad")][0]
        xs = np.linspace(1, r["n_evals"], len(r["history"]))
        ax.plot(xs, r["history"], label="MLP-GWO (meilleur objectif)")
        ax.axhline(g["train_obj"], color="green", ls="--", label="MLP gradient (final)")
        ax.set_xlabel("évaluations de l'objectif")
        ax.set_title(tg)
        ax.set_yscale("log")
    axes[0].set_ylabel("objectif d'entraînement")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "convergence_mlp_gwo.png", dpi=120)
    plt.close(fig)

    durations.append(("total", time.perf_counter() - T0))
    pd.DataFrame(durations, columns=["etape", "duree_s"]).to_csv(out / "durees.csv", index=False)
    pd.DataFrame([{"mode": "quick" if args.quick else "complet", "gwo_budget": cfg["gwo_budget"],
                   "n_boot": cfg["n_boot"], "n_bv": cfg["n_bv"], "purge_h": PURGE_H,
                   "train_frac": TRAIN_FRAC, "fenetre_pas": WINDOW, "bloc_bootstrap": BLOCK_LEN,
                   "seuil_pas_court_m": SHORT_STEP_M, "n_variables": len(FEATURES),
                   "workers": args.workers}]).to_csv(out / "configuration.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\nMétriques (valeur [IC 95 %]) :")
    show = res.assign(v=res.apply(lambda r: f"{r.valeur:.3f} [{r.ic_bas:.3f}, {r.ic_haut:.3f}]", axis=1))
    print(show.pivot_table(index=["analyse", "decoupage", "cible", "metrique"], columns="modele", values="v",
                           aggfunc="first")[list(MODELS)].to_string())
    print("\nVerdict contre la meilleure référence naïve :")
    print(ver[["analyse", "decoupage", "cible", "metrique", "reference_naive", "modele", "gain",
               "gain_ic_bas", "gain_ic_haut", "verdict", "gain_ic_loups_bas", "gain_ic_loups_haut",
               "verdict_loups"]].round(4).to_string(index=False))
    print("\nBiais-variance :")
    print(bv.round(4).to_string(index=False))
    print("\nObjectif d'entraînement (temporel, tous) :")
    print(fit_df[(fit_df.analyse == "tous") & (fit_df.decoupage == "temporel")
                 & fit_df.modele.isin(["mlp_gwo", "mlp_grad"])][["cible", "modele", "objectif_train",
                                                                  "duree_s", "n_evals_gwo", "n_iter_adam"]]
          .to_string(index=False))
    print("\nDurées (s) :")
    for k, v in durations:
        print(f"  {k}: {v:.1f}")


if __name__ == "__main__":
    main()
