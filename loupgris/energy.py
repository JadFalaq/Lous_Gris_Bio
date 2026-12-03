"""Application smart city : planification sur 24 h d'une batterie de quartier.

Données entièrement SYNTHÉTIQUES, non calibrées sur des données réelles ;
unités monétaires (u.m.) fictives. Rien n'est affirmé sur des tarifs réels.
Le plan d'analyse est fixé dans results/energy/NOTES.md (« Plan fixé avant
exécution ») ; les paramètres ci-dessous en sont la transcription exacte.

Conventions (choix d'implémentation, documentés) :
- pas t = 0..23 ; la valeur horaire (charge, solaire, tarif) est évaluée à
  l'heure h = t (début du pas). Tarif : creuse t in [0, 7), pleine
  t in [7, 18) et [22, 24), pointe t in [18, 22).
- p_t > 0 : charge ; p_t < 0 : décharge ; p_t in [-Pmax, Pmax].
- E_{t+1} = E_t + eta_c max(p_t, 0) - max(-p_t, 0) / eta_d ; contraintes
  10 % <= E_t / E <= 90 % pour t = 1..24 (E_0 = 50 % les vérifie), E_24 >= E_0.
- g_t = charge_t - solaire_t + p_t (kW sur 1 h = kWh) ;
  coût A = sum_t [prix_achat_t max(g_t, 0) - prix_revente max(-g_t, 0)] ;
  coût B = coût A + c_deg sum_t p_t^2.
- violation = sum_t [max(0, 0.1E - E_t) + max(0, E_t - 0.9E)] + max(0, E_0 - E_24) ;
  objectif pénalisé = coût + lambda * violation, lambda = 10 u.m./kWh.
  Solution non réalisable : un terme de violation > 1e-6 kWh.
- Générateur du scénario : ``np.random.default_rng((SCENARIO_STREAM, seed))``,
  distinct de ``np.random.default_rng(seed)`` utilisé par les algorithmes.
  Ordre des tirages : facteur de nuages U(0,3 ; 1), puis 24 bruits N(1 ; 0,05^2).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog, minimize

TAG = "SYNTHÉTIQUE"

# ------------------------------------------------------------------ paramètres
T = 24
CAPACITY = 200.0          # kWh
PMAX = 50.0               # kW
ETA_C = 0.95
ETA_D = 0.95
E0_FRAC = 0.5
E_MIN_FRAC = 0.10
E_MAX_FRAC = 0.90
PRICE_OFF, PRICE_FULL, PRICE_PEAK = 0.08, 0.15, 0.25   # u.m./kWh
SELL_PRICE = 0.05
C_DEG = 0.0005            # u.m./kW^2 par heure (version B)
LAMBDA = 10.0             # u.m. par kWh de violation
FEAS_TOL = 1e-6           # kWh
SHIFT_FRAC = 0.4          # réécriture décalée : u = p + 0.4 Pmax
SCENARIO_STREAM = 20261203  # identifiant du flux aléatoire des scénarios

HOURS = np.arange(T, dtype=float)


def tariff() -> np.ndarray:
    """Tarif d'achat horaire (u.m./kWh)."""
    t = HOURS
    price = np.full(T, PRICE_FULL)
    price[t < 7] = PRICE_OFF
    price[(t >= 18) & (t < 22)] = PRICE_PEAK
    return price


@dataclass
class Scenario:
    """Un scénario SYNTHÉTIQUE de 24 h."""

    seed: int
    load: np.ndarray
    solar: np.ndarray
    cloud: float
    buy: np.ndarray = field(default_factory=tariff)
    sell: float = SELL_PRICE
    capacity: float = CAPACITY
    pmax: float = PMAX
    eta_c: float = ETA_C
    eta_d: float = ETA_D

    @property
    def e0(self) -> float:
        return E0_FRAC * self.capacity

    @property
    def e_min(self) -> float:
        return E_MIN_FRAC * self.capacity

    @property
    def e_max(self) -> float:
        return E_MAX_FRAC * self.capacity

    @property
    def net(self) -> np.ndarray:
        """Demande nette sans batterie : charge - solaire."""
        return self.load - self.solar


def make_scenario(seed: int) -> Scenario:
    """Scénario SYNTHÉTIQUE de la graine ``seed`` (générateur dédié)."""
    rng = np.random.default_rng((SCENARIO_STREAM, int(seed)))
    cloud = float(rng.uniform(0.3, 1.0))
    noise = rng.normal(1.0, 0.05, size=T)
    h = HOURS
    base = 40.0 + 30.0 * np.exp(-0.5 * ((h - 8.0) / 1.5) ** 2) \
        + 50.0 * np.exp(-0.5 * ((h - 20.0) / 2.0) ** 2)
    load = base * noise
    solar = 80.0 * np.exp(-0.5 * ((h - 13.0) / 3.0) ** 2)
    solar[(h < 6) | (h > 20)] = 0.0
    solar = solar * cloud
    return Scenario(seed=int(seed), load=load, solar=solar, cloud=cloud)


# ------------------------------------------------------------------ dynamique
def soc(p: np.ndarray, sc: Scenario) -> np.ndarray:
    """Niveaux E_1..E_24 (forme (..., 24)) pour p de forme (..., 24)."""
    p = np.asarray(p, dtype=float)
    delta = sc.eta_c * np.maximum(p, 0.0) - np.maximum(-p, 0.0) / sc.eta_d
    return sc.e0 + np.cumsum(delta, axis=-1)


def grid(p: np.ndarray, sc: Scenario) -> np.ndarray:
    """Puissance soutirée au réseau g_t (> 0 achat, < 0 revente)."""
    return sc.net + np.asarray(p, dtype=float)


def cost(p: np.ndarray, sc: Scenario, version: str = "A") -> np.ndarray:
    """Coût (u.m.) sans pénalité, versions A ou B ; vectorisé sur (..., 24)."""
    p = np.asarray(p, dtype=float)
    g = grid(p, sc)
    c = np.sum(sc.buy * np.maximum(g, 0.0) - sc.sell * np.maximum(-g, 0.0), axis=-1)
    if version == "B":
        c = c + C_DEG * np.sum(p * p, axis=-1)
    elif version != "A":
        raise ValueError("version doit être 'A' ou 'B'")
    return c


def violation_terms(p: np.ndarray, sc: Scenario) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(sous la borne basse (...,24), au-dessus de la borne haute (...,24), déficit final (...))."""
    E = soc(p, sc)
    low = np.maximum(sc.e_min - E, 0.0)
    high = np.maximum(E - sc.e_max, 0.0)
    final = np.maximum(sc.e0 - E[..., -1], 0.0)
    return low, high, final


def violation(p: np.ndarray, sc: Scenario) -> np.ndarray:
    """Violation totale (kWh) : somme des dépassements et du déficit final."""
    low, high, final = violation_terms(p, sc)
    return low.sum(axis=-1) + high.sum(axis=-1) + final


def max_violation(p: np.ndarray, sc: Scenario) -> np.ndarray:
    """Plus grand terme de violation (kWh)."""
    low, high, final = violation_terms(p, sc)
    return np.maximum(np.maximum(low.max(axis=-1), high.max(axis=-1)), final)


def is_feasible(p: np.ndarray, sc: Scenario, tol: float = FEAS_TOL) -> np.ndarray:
    """Réalisable : aucun terme de violation > tol (kWh) et p dans les bornes."""
    p = np.asarray(p, dtype=float)
    inb = np.all(np.abs(p) <= sc.pmax + 1e-9, axis=-1)
    return (max_violation(p, sc) <= tol) & inb


def penalized(p: np.ndarray, sc: Scenario, version: str = "A") -> np.ndarray:
    """Objectif pénalisé = coût + lambda * violation (vectorisé)."""
    return cost(p, sc, version) + LAMBDA * violation(p, sc)


def make_objective(sc: Scenario, version: str = "A", shift: float = 0.0):
    """f(x) -> float pour les optimiseurs ; p = x - shift (réécriture décalée)."""
    buy, sell, net = sc.buy, sc.sell, sc.net
    ec, ed, e0, emin, emax = sc.eta_c, sc.eta_d, sc.e0, sc.e_min, sc.e_max
    quad = version == "B"
    if version not in ("A", "B"):
        raise ValueError("version doit être 'A' ou 'B'")

    def f(x: np.ndarray) -> float:
        p = np.asarray(x, dtype=float) - shift
        g = net + p
        c = float(buy @ np.maximum(g, 0.0) - sell * np.maximum(-g, 0.0).sum())
        if quad:
            c += C_DEG * float(p @ p)
        E = e0 + np.cumsum(ec * np.maximum(p, 0.0) - np.maximum(-p, 0.0) / ed)
        v = float(np.maximum(emin - E, 0.0).sum() + np.maximum(E - emax, 0.0).sum()) \
            + max(e0 - float(E[-1]), 0.0)
        return c + LAMBDA * v

    return f


def shifted_bounds(sc: Scenario) -> tuple[float, float]:
    """Domaine de u = p + 0.4 Pmax : [-0.6 Pmax, 1.4 Pmax]."""
    s = SHIFT_FRAC * sc.pmax
    return -sc.pmax + s, sc.pmax + s


# ------------------------------------------------------------------ références
@dataclass
class RefResult:
    p: np.ndarray
    cost: float          # objectif pénalisé recalculé sur p (u.m.)
    solver_obj: float    # valeur rendue par le solveur
    info: dict


def _soc_matrix(sc: Scenario) -> tuple[np.ndarray, np.ndarray]:
    """E = e0 + L @ (eta_c p+ - p-/eta_d) : matrices pour p+ et p-."""
    L = np.tril(np.ones((T, T)))
    return sc.eta_c * L, -L / sc.eta_d


def solve_lp(sc: Scenario) -> RefResult:
    """Référence exacte en version A : linprog (HiGHS).

    Variables x = [p+ (24), p- (24), g+ (24), g- (24)], p+, p- in [0, Pmax],
    g+, g- >= 0, g+ - g- = net + p+ - p-. Minimise sum buy g+ - sell g-.
    Comme sell < buy partout, séparer g est exact (convexité). Les rendements
    < 1 rendent la charge et la décharge simultanées non rentables ; c'est
    vérifié sur la solution (info['simultane_max']).
    """
    Mp, Mm = _soc_matrix(sc)
    Z = np.zeros((T, T))
    I = np.eye(T)
    c = np.concatenate([np.zeros(2 * T), sc.buy, -sc.sell * np.ones(T)])
    A_eq = np.hstack([-I, I, I, -I])
    b_eq = sc.net
    A_ub = np.vstack([
        np.hstack([Mp, Mm, Z, Z]),             # E_t <= e_max
        -np.hstack([Mp, Mm, Z, Z]),            # E_t >= e_min
        -np.hstack([Mp[-1:], Mm[-1:], np.zeros((1, 2 * T))]),  # E_24 >= e0
    ])
    b_ub = np.concatenate([np.full(T, sc.e_max - sc.e0), np.full(T, sc.e0 - sc.e_min), [0.0]])
    bounds = [(0, sc.pmax)] * (2 * T) + [(0, None)] * (2 * T)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"linprog a échoué : {res.message}")
    x = res.x
    pp, pm, gp, gm = x[:T], x[T:2 * T], x[2 * T:3 * T], x[3 * T:]
    p = pp - pm
    info = {
        "status": int(res.status),
        "simultane_max": float(np.max(np.minimum(pp, pm))),
        "g_simultane_max": float(np.max(np.minimum(gp, gm))),
        "violation": float(violation(p, sc)),
    }
    return RefResult(p=p, cost=float(penalized(p, sc, "A")), solver_obj=float(res.fun), info=info)


def _slsqp_problem(sc: Scenario):
    """Formulation lisse de la version B pour SLSQP.

    x = [p+ (24), p- (24), z (24)] ; min sum z + c_deg sum (p+ - p-)^2
    s.c. z >= buy (net + p) et z >= sell (net + p) (épigraphe du coût A,
    exact car sell < buy), bornes de niveau, E_24 >= e0. Le problème relâché
    est convexe, mais SLSQP reste un solveur local : la référence est
    présentée comme « optimum local non garanti global ».
    """
    Mp, Mm = _soc_matrix(sc)
    I = np.eye(T)
    Z = np.zeros((T, T))
    G = np.vstack([
        np.hstack([-sc.buy[:, None] * I, sc.buy[:, None] * I, I]),     # z - buy (net+p) >= 0
        np.hstack([-sc.sell * I, sc.sell * I, I]),                      # z - sell (net+p) >= 0
        -np.hstack([Mp, Mm, Z]),                                        # e_max - E >= 0
        np.hstack([Mp, Mm, Z]),                                         # E - e_min >= 0
        np.hstack([Mp[-1:], Mm[-1:], np.zeros((1, T))]),                # E_24 - e0 >= 0
    ])
    h = np.concatenate([
        -sc.buy * sc.net, -sc.sell * sc.net,
        np.full(T, sc.e_max - sc.e0), np.full(T, sc.e0 - sc.e_min), [0.0],
    ])
    # contraintes : G @ x + h >= 0

    def fun(x):
        d = x[:T] - x[T:2 * T]
        return float(x[2 * T:].sum() + C_DEG * d @ d)

    def jac(x):
        d = x[:T] - x[T:2 * T]
        return np.concatenate([2 * C_DEG * d, -2 * C_DEG * d, np.ones(T)])

    cons = [{"type": "ineq", "fun": lambda x: G @ x + h, "jac": lambda x: G}]
    bounds = [(0, sc.pmax)] * (2 * T) + [(None, None)] * T
    return fun, jac, cons, bounds


def _split(p: np.ndarray, sc: Scenario) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), -sc.pmax, sc.pmax)
    g = sc.net + p
    z = np.maximum(sc.buy * g, sc.sell * g)
    return np.concatenate([np.maximum(p, 0), np.maximum(-p, 0), z])


def slsqp_starts(sc: Scenario, p_lp: np.ndarray) -> dict[str, np.ndarray]:
    """Démarrages fixés a priori : solution A, p = 0, règle simple, 0,5 x solution A."""
    return {
        "solution_A": np.asarray(p_lp, dtype=float),
        "zero": np.zeros(T),
        "regle_simple": simple_rule(sc),
        "demi_solution_A": 0.5 * np.asarray(p_lp, dtype=float),
    }


def solve_slsqp(sc: Scenario, p_lp: np.ndarray | None = None) -> RefResult:
    """Référence version B : meilleur de plusieurs démarrages SLSQP (optimum LOCAL)."""
    if p_lp is None:
        p_lp = solve_lp(sc).p
    fun, jac, cons, bounds = _slsqp_problem(sc)
    best = None
    per_start = {}
    for name, p0 in slsqp_starts(sc, p_lp).items():
        res = minimize(fun, _split(p0, sc), jac=jac, constraints=cons, bounds=bounds,
                       method="SLSQP", options={"maxiter": 1000, "ftol": 1e-12})
        x = res.x
        p = np.clip(x[:T] - x[T:2 * T], -sc.pmax, sc.pmax)
        val = float(penalized(p, sc, "B"))
        per_start[name] = {"obj": val, "success": bool(res.success),
                           "simultane_max": float(np.max(np.minimum(x[:T], x[T:2 * T]))),
                           "max_violation": float(max_violation(p, sc))}
        if best is None or val < best[0]:
            best = (val, p, float(res.fun), name)
    val, p, fobj, name = best
    info = {"start": name, "per_start": per_start, "violation": float(violation(p, sc)),
            "max_violation": float(max_violation(p, sc))}
    return RefResult(p=p, cost=val, solver_obj=fobj, info=info)


# ------------------------------------------------------------------ règles simples
def simple_rule(sc: Scenario) -> np.ndarray:
    """Règle simple : charger à Pmax en heures creuses jusqu'à 90 %, décharger
    en pointe jusqu'à 10 %, sous la contrainte E_24 >= E_0.

    Aucune charge n'étant prévue après la pointe, la contrainte finale impose
    de ne pas descendre sous max(10 % E, E_0) pendant la pointe (choix
    d'implémentation documenté). Les puissances sont tronquées pour atteindre
    exactement les bornes.
    """
    p = np.zeros(T)
    E = sc.e0
    floor = max(sc.e_min, sc.e0)
    for t in range(T):
        if sc.buy[t] == PRICE_OFF:
            p[t] = min(sc.pmax, max(sc.e_max - E, 0.0) / sc.eta_c)
        elif sc.buy[t] == PRICE_PEAK:
            p[t] = -min(sc.pmax, max(E - floor, 0.0) * sc.eta_d)
        E = E + sc.eta_c * max(p[t], 0.0) - max(-p[t], 0.0) / sc.eta_d
    return p


def no_battery(sc: Scenario) -> np.ndarray:
    return np.zeros(T)


# ------------------------------------------------------------------ exécution d'un algorithme
ALGOS_STOCH = ("GWO", "GWO+controleur", "PSO", "RS")


def scenario_fingerprint(sc: Scenario) -> str:
    """Empreinte du scénario (pour vérifier qu'il est identique entre algorithmes)."""
    import hashlib
    arr = np.concatenate([sc.load, sc.solar, sc.buy, [sc.sell, sc.cloud]])
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def run_algorithm(algo: str, version: str, seed: int, budget: int, shifted: bool = False) -> dict:
    """Lance un algorithme stochastique sur le scénario ``seed``.

    Graine de l'algorithme = graine du scénario. ``shifted`` : réécriture
    décalée (variable u = p + 0,4 Pmax, u in [-0,6 Pmax, 1,4 Pmax]).
    Renvoie p (dans la variable d'origine), l'objectif pénalisé, le coût,
    la violation et l'empreinte du scénario.
    """
    import time

    from loupgris.baselines import pso_optimize, random_search
    from loupgris.controller import HMMFuzzyController
    from loupgris.gwo import gwo_optimize

    sc = make_scenario(seed)
    shift = SHIFT_FRAC * sc.pmax if shifted else 0.0
    lb, ub = (shifted_bounds(sc) if shifted else (-sc.pmax, sc.pmax))
    f = make_objective(sc, version, shift=shift)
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
    p = np.asarray(res.best_x, dtype=float) - shift
    return {
        "algo": algo, "version": version, "seed": int(seed), "ecriture": "decalee" if shifted else "centree",
        "budget": int(budget), "n_evals": int(res.n_evals), "best_f": float(res.best_f),
        "objectif": float(penalized(p, sc, version)), "cout": float(cost(p, sc, version)),
        "violation": float(violation(p, sc)), "max_violation": float(max_violation(p, sc)),
        "realisable": bool(is_feasible(p, sc)), "temps_s": dt,
        "scenario": scenario_fingerprint(sc), "p": p,
    }
