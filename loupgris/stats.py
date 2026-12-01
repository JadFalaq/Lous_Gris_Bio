"""Tests statistiques pour la comparaison d'optimiseurs (Demšar 2006).

- Friedman (blocs = graines appariées, ou problèmes) : différence globale
  entre k algorithmes.
- Wilcoxon signé apparié (par graine : même problème, même décalage) avec
  ``zero_method="pratt"`` (Pratt 1959 : les égalités exactes, fréquentes quand
  deux algorithmes atteignent l'optimum, restent dans le classement au lieu
  d'être jetées).
- Correction de Holm (1979), step-down, qui contrôle le taux d'erreur par
  famille (FWER) sans hypothèse de dépendance.
- Taille d'effet : corrélation rang-bisériale appariée (Kerby 2014),
  r = (R+ - R-) / (R+ + R-) sur les différences non nulles, dans [-1, 1].
  Choix : même famille que le Wilcoxon (rangs des |différences|), donc de
  même sens que le test. Attention, ce ne sont PAS exactement les mêmes rangs
  qu'avec ``zero_method="pratt"`` : Pratt classe les différences nulles
  (elles occupent les plus petits rangs) avant de les exclure de R+ et R-,
  alors que r est calculé ici en rangeant les seules différences non nulles
  (Kerby 2014). En présence de zéros, r et la statistique du test peuvent
  donc différer légèrement. Elle ne suppose ni normalité ni échelle (les erreurs
  varient sur des dizaines d'ordres de grandeur), et s'interprète
  directement. Convention ici : d = a - b ; r < 0 signifie que ``a`` a les
  plus petites erreurs (``a`` meilleur en minimisation).

``StatLedger`` enregistre CHAQUE test réalisé, pour rapporter le nombre total
de tests et appliquer Holm à la fois par famille locale et sur l'ensemble de
la campagne (correction globale).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps


def holm(pvalues: np.ndarray | list[float]) -> np.ndarray:
    """p-valeurs ajustées de Holm (1979), dans l'ordre d'entrée.

    p_adj(i) = max_{j <= i} min(1, (m - j + 1) p_(j)) sur les p triées.
    Les NaN sont conservés et ne comptent pas dans m.
    """
    p = np.asarray(pvalues, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = pv.size
    if m == 0:
        return out
    order = np.argsort(pv, kind="stable")
    adj = np.minimum(1.0, (m - np.arange(m)) * pv[order])
    adj = np.maximum.accumulate(adj)
    res = np.empty(m)
    res[order] = adj
    out[ok] = res
    return out


def rank_biserial_paired(a: np.ndarray, b: np.ndarray) -> float:
    """Corrélation rang-bisériale appariée (Kerby 2014) de d = a - b.

    r = (somme des rangs des d > 0 - somme des rangs des d < 0) / somme des
    rangs, différences nulles exclues. 0 si toutes les différences sont nulles.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    r = sps.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def wilcoxon_paired(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Wilcoxon signé apparié bilatéral + taille d'effet.

    Renvoie p (1.0 si toutes les différences sont nulles), la statistique,
    le nombre de paires non égales, r rang-bisérial, la médiane des
    différences et la proportion de graines où a < b.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("échantillons appariés de tailles différentes")
    d = a - b
    n_nz = int(np.count_nonzero(d))
    if n_nz == 0:
        stat, p = np.nan, 1.0
    else:
        res = sps.wilcoxon(a, b, zero_method="pratt", alternative="two-sided")
        stat, p = float(res.statistic), float(res.pvalue)
    return {
        "stat": stat,
        "p": p,
        "n": int(a.size),
        "n_nonzero": n_nz,
        "rank_biserial": rank_biserial_paired(a, b),
        "median_diff": float(np.median(d)),
        "frac_a_better": float(np.mean(a < b)),
    }


def friedman(matrix: np.ndarray) -> dict[str, Any]:
    """Test de Friedman sur une matrice (blocs x algorithmes).

    Rang 1 = plus petite valeur (meilleure). Renvoie la statistique, p et les
    rangs moyens. p = 1.0 si toutes les valeurs de chaque bloc sont égales.
    """
    M = np.asarray(matrix, dtype=float)
    if M.ndim != 2 or M.shape[1] < 3:
        raise ValueError("Friedman exige une matrice blocs x (k >= 3) algorithmes")
    ranks = np.apply_along_axis(sps.rankdata, 1, M)
    mean_ranks = ranks.mean(axis=0)
    if np.all(M == M[:, :1]):
        return {"stat": 0.0, "p": 1.0, "mean_ranks": mean_ranks}
    res = sps.friedmanchisquare(*[M[:, j] for j in range(M.shape[1])])
    return {"stat": float(res.statistic), "p": float(res.pvalue), "mean_ranks": mean_ranks}


@dataclass
class StatLedger:
    """Registre de tous les tests d'une campagne.

    Chaque test ajouté porte une ``family`` (famille locale, p. ex. un
    problème). ``table()`` donne les p brutes, Holm local (par famille) et
    Holm global (sur TOUS les tests enregistrés).
    """

    alpha: float = 0.05
    rows: list[dict[str, Any]] = field(default_factory=list)

    def add(self, kind: str, family: str, label: str, p: float, **info: Any) -> None:
        self.rows.append({"kind": kind, "family": family, "label": label, "p": float(p), **info})

    @property
    def n_tests(self) -> int:
        return len(self.rows)

    def table(self) -> pd.DataFrame:
        df = pd.DataFrame(self.rows)
        if df.empty:
            return df
        df["p_holm_local"] = np.nan
        for _, idx in df.groupby("family").groups.items():
            df.loc[idx, "p_holm_local"] = holm(df.loc[idx, "p"].to_numpy())
        df["p_holm_global"] = holm(df["p"].to_numpy())
        df["sig_brut"] = df["p"] < self.alpha
        df["sig_local"] = df["p_holm_local"] < self.alpha
        df["sig_global"] = df["p_holm_global"] < self.alpha
        df["perdu_par_correction_globale"] = df["sig_local"] & ~df["sig_global"]
        return df
