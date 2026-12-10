"""Application énergie sur DONNÉES RÉELLES OUVERTES (PVGIS, LCL) + HYPOTHÈSES.

Ce module charge les sources téléchargées par
``scripts/fetch_energy_data.py`` dans ``data/energy/``, les convertit en kW
moyens horaires, gère fuseaux et calendrier, et construit des journées de
24 h (une journée = un scénario). La seconde partie définit le problème
d'autoconsommation (achat plat, revente plus basse) en réutilisant
``loupgris/energy.py`` (dynamique, violation, linprog), la règle gloutonne
et la référence SLSQP de la version B.

Sources
-------
- Charge : « SmartMeter Energy Consumption Data in London Households »
  (UK Power Networks, Low Carbon London ; London Datastore ; CC BY 4.0).
  kWh par demi-heure, Londres, déc. 2011 - fév. 2014. Ce sont de vrais
  foyers LONDONIENS : les placer « à Casablanca » est un ASSEMBLAGE de deux
  sources réelles, pas une mesure d'un quartier marocain.
- Solaire : PVGIS 5.3 (JRC), ``seriescalc``, base PVGIS-SARAH3 :
  ESTIMATIONS SATELLITAIRES de la production d'un système de 1 kWc à
  Casablanca, horodatées en UTC.

Conventions (choix documentés)
------------------------------
- LCL : les horodatages sont en GMT/UTC, sans heure d'été (vérifié sur les
  données : 48 relevés les jours de changement d'heure britannique, et des
  relevés existent entre 01:00 et 02:00 le 31/03/2013, heure qui n'existe
  pas à Londres ce jour-là). HYPOTHÈSE : l'horodatage marque le DÉBUT de la
  demi-heure (option ``label="end"`` disponible).
- Une heure n'est valide que si ses deux demi-heures sont présentes ;
  kW moyen sur l'heure = somme des deux kWh demi-horaires / 1 h.
- PVGIS : ``P`` (W) à « AAAAMMJJ:HHMM » UTC. HYPOTHÈSE : la valeur
  représente l'heure [HH:00, HH+1:00) UTC (les minutes, :09 pour SARAH3,
  sont le décalage du créneau satellitaire).
- Heure locale : Europe/London pour la charge (comportement des ménages
  réglé sur l'horloge locale), Africa/Casablanca pour le PV (base IANA
  tzdata ; en 2012-2013 le Maroc passait à UTC+1 l'été avec suspension
  pendant le ramadan). Une journée locale n'est retenue que si elle compte
  exactement 24 heures 0..23 valides : les jours de changement d'heure
  (23 ou 25 h) sont EXCLUS.
- Même jour calendaire : la date locale de Londres et la date locale de
  Casablanca ont les mêmes année-mois-jour.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TAG = "DONNÉES RÉELLES (assemblage Londres + Casablanca)"
T = 24
HOURS = list(range(T))
LONDON_TZ = "Europe/London"
CASA_TZ = "Africa/Casablanca"

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "energy"
LCL_COLUMNS = ["household", "group", "time", "kwh"]


# ------------------------------------------------------------------ chargement
def read_lcl(paths, groups: tuple[str, ...] | None = None) -> tuple[pd.DataFrame, dict]:
    """Lit des parties LCL (CSV ou CSV.gz). Retourne (données, bilan du nettoyage).

    Colonnes : household, group, time_utc (tz UTC), kwh (float, NaN si « Null »).
    Nettoyage : horodatages hors grille :00/:30 écartés ; doublons
    (household, time_utc) : premier gardé.
    """
    frames = []
    for p in paths:
        d = pd.read_csv(p, dtype=str)
        d.columns = LCL_COLUMNS
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    n0 = len(df)
    df["group"] = df["group"].str.strip()
    df["kwh"] = pd.to_numeric(df["kwh"].str.strip(), errors="coerce")
    n_null = int(df["kwh"].isna().sum())
    t = pd.to_datetime(df["time"].str.strip(), format="ISO8601")
    df["time_utc"] = t.dt.tz_localize("UTC")
    on_grid = (t.dt.minute % 30 == 0) & (t.dt.second == 0) & (t.dt.microsecond == 0)
    n_off = int((~on_grid).sum())
    df = df.loc[on_grid, ["household", "group", "time_utc", "kwh"]]
    dup = df.duplicated(["household", "time_utc"], keep="first")
    n_dup = int(dup.sum())
    df = df.loc[~dup]
    if groups is not None:
        df = df[df["group"].isin(groups)]
    df = df.sort_values(["household", "time_utc"]).reset_index(drop=True)
    report = {"lignes_lues": n0, "valeurs_Null": n_null, "hors_grille_30min": n_off,
              "doublons": n_dup, "lignes_gardees": len(df),
              "foyers": int(df["household"].nunique())}
    return df, report


def read_pvgis(path) -> tuple[pd.Series, dict]:
    """Lit le JSON PVGIS seriescalc. Retourne (kW par kWc, indexé par l'heure UTC de début ; méta)."""
    js = json.loads(Path(path).read_text())
    hourly = pd.DataFrame(js["outputs"]["hourly"])
    t = pd.to_datetime(hourly["time"], format="%Y%m%d:%H%M").dt.tz_localize("UTC").dt.floor("h")
    peak = float(js["inputs"]["pv_module"]["peak_power"])
    s = pd.Series(hourly["P"].to_numpy(float) / 1000.0 / peak, index=pd.DatetimeIndex(t),
                  name="pv_kw_per_kwp")
    return s, js["inputs"]


# ------------------------------------------------------------------ unités
def halfhour_kwh_to_hourly_kw(df: pd.DataFrame, label: str = "start") -> pd.DataFrame:
    """kWh par demi-heure (colonnes household, time_utc, kwh) -> kW moyen horaire.

    kW moyen sur [h, h+1) = (kWh de [h, h+30 min) + kWh de [h+30 min, h+1)) / 1 h.
    Une heure à laquelle il manque une demi-heure (ou une valeur NaN) est NaN.
    """
    if label not in ("start", "end"):
        raise ValueError("label doit valoir 'start' ou 'end'")
    d = df[["household", "time_utc", "kwh"]].copy()
    if label == "end":
        d["time_utc"] = d["time_utc"] - pd.Timedelta(minutes=30)
    d["hour"] = d["time_utc"].dt.floor("h")
    g = d.groupby(["household", "hour"])["kwh"]
    out = pd.DataFrame({"kwh": g.sum(min_count=1), "n": g.count()}).reset_index()
    out["kw"] = np.where(out["n"] == 2, out["kwh"], np.nan)  # kWh sur 1 h = kW moyen
    return out.rename(columns={"hour": "time_utc"})[["household", "time_utc", "kw"]]


def minute_kw_to_hourly_kw(s: pd.Series, min_count: int = 60) -> pd.Series:
    """Puissance moyenne par minute (kW) -> kW moyen horaire.

    Moyenne arithmétique des minutes de [h, h+1) ; NaN si moins de
    ``min_count`` minutes valides (60 par défaut : heure complète exigée).
    """
    r = s.resample("h")
    m, c = r.mean(), r.count()
    return m.where(c >= min_count)


def to_local(times, tz: str):
    """Convertit des horodatages UTC (naïfs = UTC) dans le fuseau ``tz``."""
    idx = pd.DatetimeIndex(times)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    return idx.tz_convert(tz)


def daily_profiles(times, values, tz: str, keys=None) -> pd.DataFrame:
    """Profils journaliers de 24 h en heure locale.

    Ne garde que les journées locales ayant exactement 24 valeurs non NaN aux
    heures 0..23, chacune une fois : les jours de changement d'heure (23 ou
    25 h locales) sont exclus. Index : date (ou (clé, date)) ; colonnes 0..23.
    """
    loc = to_local(times, tz)
    d = pd.DataFrame({"date": loc.date, "hour": loc.hour, "v": np.asarray(values, float)})
    by = ["date"]
    if keys is not None:
        d.insert(0, "key", np.asarray(keys))
        by = ["key", "date"]
    stats = d.groupby(by).agg(n=("hour", "size"), nh=("hour", "nunique"),
                              ok=("v", lambda v: bool(np.isfinite(v).all())))
    good = stats[(stats["n"] == T) & (stats["nh"] == T) & stats["ok"]].index
    d = d.set_index(by)
    d = d[d.index.isin(good)].reset_index()
    wide = d.pivot_table(index=by, columns="hour", values="v", aggfunc="first")
    wide = wide.reindex(columns=HOURS)
    wide.columns.name = None
    return wide


def scale_pv(profile_per_kwp, kwp: float) -> np.ndarray:
    """Production d'une installation de ``kwp`` kWc (production linéaire en kWc)."""
    if kwp < 0:
        raise ValueError("puissance installée négative")
    return np.asarray(profile_per_kwp, float) * float(kwp)


def aggregate(profiles) -> np.ndarray:
    """Charge d'un quartier = somme des profils des foyers (lignes)."""
    a = np.asarray(profiles, float)
    if a.ndim != 2 or a.shape[1] != T:
        raise ValueError("attendu : matrice (N, 24)")
    return a.sum(axis=0)


# ------------------------------------------------------------------ scénario
@dataclass
class RealDay:
    """Une journée de 24 h (heure locale) construite à partir de données réelles."""

    date: object
    load: np.ndarray          # kW moyens horaires du quartier (N foyers londoniens)
    solar: np.ndarray         # kW moyens horaires, PV de Casablanca, pv_kwp kWc
    households: tuple
    pv_kwp: float
    tag: str = TAG


def build_day(load_profiles: pd.DataFrame, pv_profiles: pd.DataFrame, date, n: int,
              pv_kwp: float, rng: np.random.Generator) -> RealDay:
    """Tire ``n`` foyers distincts ayant une journée valide à ``date`` et ajoute le PV du même jour.

    ``load_profiles`` : index (household, date), colonnes 0..23 (kW).
    ``pv_profiles`` : index date, colonnes 0..23 (kW par kWc).
    """
    day = load_profiles.xs(date, level=1)
    ids = np.array(sorted(day.index))
    if len(ids) < n:
        raise ValueError(f"{date} : {len(ids)} foyers valides < N = {n}")
    if date not in pv_profiles.index:
        raise ValueError(f"{date} : pas de profil PV valide")
    pick = tuple(rng.choice(ids, size=n, replace=False))
    load = aggregate(day.loc[list(pick)].to_numpy())
    solar = scale_pv(pv_profiles.loc[date].to_numpy(), pv_kwp)
    return RealDay(date=date, load=load, solar=solar, households=pick, pv_kwp=float(pv_kwp))


def eligible_dates(load_profiles: pd.DataFrame, pv_profiles: pd.DataFrame, n: int) -> list:
    """Dates ayant au moins ``n`` foyers valides et un profil PV valide."""
    counts = load_profiles.groupby(level=1).size()
    ok = counts[counts >= n].index
    return sorted(set(ok) & set(pv_profiles.index))


# ------------------------------------------------------------------ pipeline
def lcl_paths(data_dir: Path = DATA) -> list[Path]:
    return sorted((data_dir / "lcl").glob("LCL-June2015v2_*.csv.gz"),
                  key=lambda p: int(p.name.split("_")[-1].split(".")[0]))


def load_all(data_dir: Path = DATA, groups: tuple[str, ...] | None = ("Std",)):
    """Charge tout et renvoie (profils de charge, profils PV, bilans)."""
    raw, rep = read_lcl(lcl_paths(data_dir), groups=groups)
    hourly = halfhour_kwh_to_hourly_kw(raw)
    load = daily_profiles(hourly["time_utc"], hourly["kw"], LONDON_TZ, keys=hourly["household"])
    pv_utc, meta = read_pvgis(data_dir / "pvgis" / "pvgis_casablanca_2011_2014_1kWp.json")
    pv = daily_profiles(pv_utc.index, pv_utc.to_numpy(), CASA_TZ)
    return load, pv, {"lcl": rep, "pvgis_inputs": meta, "raw": raw, "hourly": hourly,
                      "pv_utc": pv_utc}


def season(dates) -> np.ndarray:
    """Saison météorologique : DJF, MAM, JJA, SON."""
    m = pd.DatetimeIndex(pd.to_datetime(list(dates))).month
    return np.select([m.isin([12, 1, 2]), m.isin([3, 4, 5]), m.isin([6, 7, 8])],
                     ["DJF", "MAM", "JJA"], "SON")


# ================================================================== problème d'optimisation
# Paramètres du plan (results/energy_real/NOTES.md, « Plan fixé avant exécution »).
# Les prix et la batterie passent par la dataclass ``energy.Scenario`` ; c_deg et
# lambda sont paramétrés ici car ce sont des constantes de module dans energy.py.
from loupgris import energy as en  # noqa: E402

LABEL = "DONNÉES RÉELLES OUVERTES (PVGIS, LCL) + HYPOTHÈSES"
BUY_PRICE = 1.07689     # DH/kWh HT, plat (HYPOTHÈSE : grille Redal 2023, tranche 211-310 kWh/mois)
SELL_PRICE = 0.18       # DH/kWh (HYPOTHÈSE : ANRE 04/26 hors pointe, défini en moyenne tension)
C_DEG = 0.0036          # DH/kW^2 par heure (version B)
LAMBDA = 50.0           # DH par kWh de violation
PV_KWP = 120.0
N_HOUSEHOLDS = 100
PLAN_SEED = 20261204
BUDGET = 20_000
SEASON_COUNTS = (("DJF", 8), ("MAM", 7), ("JJA", 7), ("SON", 8))


def make_problem(load, solar, sell: float = SELL_PRICE, buy: float = BUY_PRICE, seed: int = 0) -> "en.Scenario":
    """Scénario au format de ``energy.Scenario`` : achat plat, revente plus basse.

    Batterie, rendements, bornes et E_0 : valeurs par défaut de energy.py
    (200 kWh, 50 kW, 0,95, 10-90 %, 50 %), identiques au plan.
    """
    load = np.asarray(load, float)
    solar = np.asarray(solar, float)
    if load.shape != (T,) or solar.shape != (T,):
        raise ValueError("charge et solaire : 24 valeurs horaires (kW)")
    return en.Scenario(seed=int(seed), load=load, solar=solar, cloud=float("nan"),
                       buy=np.full(T, float(buy)), sell=float(sell))


def cost(p, sc, version: str = "A", c_deg: float = C_DEG) -> np.ndarray:
    """Coût (DH) : coût A de energy.py (prix du scénario) + c_deg sum p^2 en version B."""
    p = np.asarray(p, float)
    c = en.cost(p, sc, "A")
    if version == "B":
        c = c + c_deg * np.sum(p * p, axis=-1)
    elif version != "A":
        raise ValueError("version doit être 'A' ou 'B'")
    return c


def penalized(p, sc, version: str = "A", c_deg: float = C_DEG, lam: float = LAMBDA) -> np.ndarray:
    """Objectif pénalisé = coût + lambda * violation (violation de energy.py, en kWh)."""
    return cost(p, sc, version, c_deg) + lam * en.violation(p, sc)


def make_objective(sc, version: str = "A", shift: float = 0.0, c_deg: float = C_DEG, lam: float = LAMBDA):
    """f(x) -> float pour les optimiseurs ; p = x - shift. Même calcul que ``penalized``."""
    if version not in ("A", "B"):
        raise ValueError("version doit être 'A' ou 'B'")
    buy, sell, net = sc.buy, sc.sell, sc.net
    ec, ed, e0, emin, emax = sc.eta_c, sc.eta_d, sc.e0, sc.e_min, sc.e_max
    quad = c_deg if version == "B" else 0.0

    def f(x) -> float:
        p = np.asarray(x, float) - shift
        g = net + p
        c = float(buy @ np.maximum(g, 0.0) - sell * np.maximum(-g, 0.0).sum()) + quad * float(p @ p)
        E = e0 + np.cumsum(ec * np.maximum(p, 0.0) - np.maximum(-p, 0.0) / ed)
        v = float(np.maximum(emin - E, 0.0).sum() + np.maximum(E - emax, 0.0).sum()) + max(e0 - float(E[-1]), 0.0)
        return c + lam * v

    return f


def greedy_rule(sc) -> np.ndarray:
    """Règle gloutonne d'autoconsommation (définition figée avant exécution, NOTES.md).

    net_t = charge_t - solaire_t ; réserve F_t = max(e_min, E_0 - eta_c *
    sum_{s>t} min(Pmax, max(-net_s, 0))).
    - net_t < 0 : p_t = min(Pmax, -net_t, (e_max - E)/eta_c)        (charge du surplus)
    - net_t > 0 : p_t = -min(Pmax, net_t, max(E - F_t, 0) * eta_d)   (décharge de la demande nette)
    - sinon p_t = 0 ; puis E <- E + eta_c max(p,0) - max(-p,0)/eta_d.
    Jamais de charge depuis le réseau ni de décharge vers le réseau.
    """
    net = sc.net
    surplus = np.minimum(sc.pmax, np.maximum(-net, 0.0))
    p = np.zeros(T)
    E = sc.e0
    for t in range(T):
        floor = max(sc.e_min, sc.e0 - sc.eta_c * surplus[t + 1:].sum())
        if net[t] < 0:
            p[t] = min(sc.pmax, -net[t], max(sc.e_max - E, 0.0) / sc.eta_c)
        elif net[t] > 0:
            p[t] = -min(sc.pmax, net[t], max(E - floor, 0.0) * sc.eta_d)
        E = E + sc.eta_c * max(p[t], 0.0) - max(-p[t], 0.0) / sc.eta_d
    return p


def solve_lp(sc):
    """Référence exacte en version A : ``energy.solve_lp`` (linprog/HiGHS), objectif recalculé ici."""
    r = en.solve_lp(sc)
    r.cost = float(penalized(r.p, sc, "A"))
    return r


def solve_slsqp(sc, p_lp=None, c_deg: float = C_DEG, lam: float = LAMBDA):
    """Référence version B : formulation SLSQP de energy.py avec c_deg paramétré.

    Démarrages fixés a priori : solution A, p = 0, règle gloutonne, 0,5 x solution A.
    Optimum LOCAL (présenté comme tel).
    """
    from scipy.optimize import minimize

    if p_lp is None:
        p_lp = solve_lp(sc).p
    Mp, Mm = en._soc_matrix(sc)
    I = np.eye(T)
    Z = np.zeros((T, T))
    G = np.vstack([
        np.hstack([-sc.buy[:, None] * I, sc.buy[:, None] * I, I]),
        np.hstack([-sc.sell * I, sc.sell * I, I]),
        -np.hstack([Mp, Mm, Z]),
        np.hstack([Mp, Mm, Z]),
        np.hstack([Mp[-1:], Mm[-1:], np.zeros((1, T))]),
    ])
    h = np.concatenate([-sc.buy * sc.net, -sc.sell * sc.net,
                        np.full(T, sc.e_max - sc.e0), np.full(T, sc.e0 - sc.e_min), [0.0]])

    def fun(x):
        d = x[:T] - x[T:2 * T]
        return float(x[2 * T:].sum() + c_deg * d @ d)

    def jac(x):
        d = x[:T] - x[T:2 * T]
        return np.concatenate([2 * c_deg * d, -2 * c_deg * d, np.ones(T)])

    cons = [{"type": "ineq", "fun": lambda x: G @ x + h, "jac": lambda x: G}]
    bounds = [(0, sc.pmax)] * (2 * T) + [(None, None)] * T
    starts = {"solution_A": np.asarray(p_lp, float), "zero": np.zeros(T),
              "regle_gloutonne": greedy_rule(sc), "demi_solution_A": 0.5 * np.asarray(p_lp, float)}
    best, per = None, {}
    for name, p0 in starts.items():
        res = minimize(fun, en._split(p0, sc), jac=jac, constraints=cons, bounds=bounds,
                       method="SLSQP", options={"maxiter": 1000, "ftol": 1e-12})
        p = np.clip(res.x[:T] - res.x[T:2 * T], -sc.pmax, sc.pmax)
        val = float(penalized(p, sc, "B", c_deg, lam))
        per[name] = {"obj": val, "success": bool(res.success), "max_violation": float(en.max_violation(p, sc))}
        if best is None or val < best[0]:
            best = (val, p, float(res.fun), name)
    val, p, fobj, name = best
    return en.RefResult(p=p, cost=val, solver_obj=fobj,
                        info={"start": name, "per_start": per, "violation": float(en.violation(p, sc)),
                              "max_violation": float(en.max_violation(p, sc))})


# ------------------------------------------------------------------ scénarios du plan
def draw_dates(load_profiles: pd.DataFrame, pv_profiles: pd.DataFrame,
               n: int = N_HOUSEHOLDS, seed: int = PLAN_SEED, counts=SEASON_COUNTS) -> list:
    """30 dates : un générateur, saisons DJF, MAM, JJA, SON dans cet ordre, puis tri chronologique."""
    dates = eligible_dates(load_profiles, pv_profiles, n)
    seas = season(dates)
    rng = np.random.default_rng(seed)
    chosen = []
    for s, k in counts:
        pool = sorted(d for d, z in zip(dates, seas) if z == s)
        idx = rng.choice(len(pool), size=k, replace=False)
        chosen += [pool[j] for j in idx]
    return sorted(chosen)


def plan_scenarios(load_profiles, pv_profiles, n: int = N_HOUSEHOLDS, kwp: float = PV_KWP,
                   seed: int = PLAN_SEED) -> list[RealDay]:
    days = []
    for i, d in enumerate(draw_dates(load_profiles, pv_profiles, n, seed)):
        days.append(build_day(load_profiles, pv_profiles, d, n, kwp, np.random.default_rng((seed, i))))
    return days


def fingerprint(sc) -> str:
    import hashlib
    arr = np.concatenate([sc.load, sc.solar, sc.buy, [sc.sell, sc.pmax, sc.capacity]])
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


ALGOS_STOCH = ("GWO", "GWO+controleur", "PSO", "RS")


def run_algorithm(algo: str, sc, version: str, seed: int, budget: int = BUDGET, shifted: bool = False,
                  c_deg: float = C_DEG, lam: float = LAMBDA) -> dict:
    """Lance un algorithme stochastique sur le scénario ``sc`` (graine = ``seed``).

    ``shifted`` : variable u = p + 0,4 Pmax dans [-0,6 Pmax ; 1,4 Pmax] (energy.py).
    """
    import time

    from loupgris.baselines import pso_optimize, random_search
    from loupgris.controller import HMMFuzzyController
    from loupgris.gwo import gwo_optimize

    fp = fingerprint(sc)
    shift = en.SHIFT_FRAC * sc.pmax if shifted else 0.0
    lb, ub = (en.shifted_bounds(sc) if shifted else (-sc.pmax, sc.pmax))
    f = make_objective(sc, version, shift=shift, c_deg=c_deg, lam=lam)
    t0 = time.perf_counter()
    if algo == "GWO":
        res = gwo_optimize(f, T, lb, ub, budget, seed, n_wolves=30)
    elif algo == "GWO+controleur":
        res = gwo_optimize(f, T, lb, ub, budget, seed, n_wolves=30, controller=HMMFuzzyController())
    elif algo == "PSO":
        res = pso_optimize(f, T, lb, ub, budget, seed)
    elif algo == "RS":
        res = random_search(f, T, lb, ub, budget, seed)
    else:
        raise ValueError(f"algorithme inconnu : {algo}")
    dt = time.perf_counter() - t0
    p = np.asarray(res.best_x, float) - shift
    assert fingerprint(sc) == fp, "le scénario a été modifié par l'algorithme"
    return {"algo": algo, "version": version, "seed": int(seed), "ecriture": "decalee" if shifted else "centree",
            "budget": int(budget), "n_evals": int(res.n_evals), "best_f": float(res.best_f),
            "objectif": float(penalized(p, sc, version, c_deg, lam)), "cout": float(cost(p, sc, version, c_deg)),
            "violation": float(en.violation(p, sc)), "max_violation": float(en.max_violation(p, sc)),
            "realisable": bool(en.is_feasible(p, sc)), "temps_s": dt, "scenario": fp, "p": p}
