"""Contrôleur flou de Mamdani pour les paramètres du GWO multi-meutes.

Toutes les règles et fonctions d'appartenance ci-dessous sont FIXÉES A PRIORI
(raisonnement exploration / exploitation du GWO, Mirjalili 2014 : a grand =
exploration, a petit = exploitation). Elles n'ont été réglées sur AUCUNE
graine ni aucun problème (aucun réglage du tout, voir results/control/NOTES.md).

Entrées (contrat de ``loupgris.common.Controller``, définitions de CLAUDE.md),
toutes dans [0, 1] (écrêtées par sécurité) :
- energy   : fraction de budget restante ;
- stress   : min(1, itérations sans gain / 10) ;
- distance : distance moyenne des loups à l'alpha de leur meute / sa valeur à
  la première itération, bornée à [0, 1].

Termes d'entrée (identiques pour les trois entrées ; partition de Ruspini,
les appartenances somment à 1, donc au plus 2 x 2 x 2 = 8 règles actives) :
- bas   : 1 en 0, décroît linéairement jusqu'à 0 en 0,5 ;
- moyen : triangle (0 ; 0,5 ; 1) ;
- haut  : 0 jusqu'à 0,5, croît linéairement jusqu'à 1 en 1.

Sorties :
- a dans [0, 2], 5 termes triangulaires symétriques de demi-largeur 0,5
  centrés en nul 0 / faible 0,5 / moyen 1 / fort 1,5 / max 2 ;
- taux de migration dans [0, 1], 4 termes triangulaires de sommets
  nul 0 / faible 0,1 / moyen 0,3 / fort 0,6. Le taux maximal produit est 0,6
  PAR CONCEPTION (au-delà, la migration remplace presque toute la meute
  d'arrivée par des copies de la meute voisine, ce qui détruit la diversité
  entre meutes). Le taux par défaut du GWO multi-meutes (0,1) = « faible ».

Inférence de Mamdani : ET = min, implication = min (écrêtage du terme de
sortie), agrégation = max, défuzzification = centroïde, calculé sur une grille
régulière.

Problème du centroïde aux extrêmes, et traitement
-------------------------------------------------
Avec des termes « épaules » posés dans l'univers [0, 2], le centroïde d'un
terme extrême n'atteint jamais la borne (triangle (0, 0, 0,5) : centroïde
0,167). On aurait alors a > 0 même en toute fin de budget, et a < 2 même au
début. Traitement retenu : UNIVERS ÉTENDU. Les termes extrêmes sont des
triangles SYMÉTRIQUES centrés sur la borne (nul : (-0,5 ; 0 ; 0,5), max :
(1,5 ; 2 ; 2,5) ; taux nul : (-0,1 ; 0 ; 0,1), taux fort : (0,3 ; 0,6 ; 0,9)),
et l'univers de défuzzification est étendu en conséquence ([-0,5 ; 2,5] et
[-0,1 ; 0,9]). Le centroïde d'un terme seul vaut alors exactement son centre
(0 ou 2). Garantie : aucun autre terme ne dépasse le centre du terme extrême,
donc la masse au-delà de la borne est le miroir d'une masse au moins aussi
grande en deçà, et le centroïde reste dans [centre min, centre max]. Les
grilles sont symétriques autour de chaque centre, ce qui rend la propriété
exacte aussi en discret. Un écrêtage final à [0, 2] et [0, 1] ne sert que de
filet de sécurité (testé : il ne modifie rien).

Base de 27 règles (energy x stress x distance), principes a priori :
- P1 : à stress et distance fixés, a ne croît pas quand l'énergie baisse
  (on explore tôt, on exploite tard, comme la loi linéaire 2 -> 0) ;
- P2 : à énergie et distance fixées, le taux de migration ne décroît pas
  quand le stress augmente (stagnation -> échanger davantage entre meutes) ;
- P3 : stagnation + meute contractée (stress haut, distance basse) -> a
  relevé par rapport au cas sans stagnation (relance de l'exploration) ;
- P4 (intention) : stagnation alors que les loups sont encore dispersés
  (stress haut, distance haute) -> a NON relevé, voire abaissé, le pas étant
  déjà trop grand pour converger. Ce que vérifient EXACTEMENT les règles, en
  comparant (stress haut, distance haute) à (stress bas, distance haute) :
  énergie haute, R09 « fort » < R03 « max » (abaissé) ; énergie basse,
  R27 « faible » = R21 « faible » (non relevé) ; mais à énergie MOYENNE,
  R18 « moyen » > R12 « faible » : a est RELEVÉ, P4 n'y est PAS respecté
  (incohérence de la base écrite a priori, signalée après relecture et non
  corrigée : la corriger serait un réglage post hoc). R18 est active dans
  0 % des itérations de la campagne (results/control/activation_regles.csv).
P1 et P2 sont vrais au niveau des RÈGLES (table des conséquents, testé). Sur
la sortie continue défuzzifiée, ils ne le sont qu'à de petits artefacts du
centroïde près (sur une grille 41^3 : a diminue d'au plus 0,009 quand
l'énergie augmente ; le taux baisse d'au plus 0,005 quand le stress augmente).
Voir RULES ci-dessous, une ligne commentée par règle.
"""

from __future__ import annotations

import numpy as np

TERMS_IN: tuple[str, ...] = ("bas", "moyen", "haut")
INPUTS: tuple[str, ...] = ("energy", "stress", "distance")

# Termes de sortie : nom -> (pied gauche, centre, pied droit).
A_TERMS: dict[str, tuple[float, float, float]] = {
    "nul": (-0.5, 0.0, 0.5),       # symétrique autour de 0 (univers étendu)
    "faible": (0.0, 0.5, 1.0),
    "moyen": (0.5, 1.0, 1.5),
    "fort": (1.0, 1.5, 2.0),
    "max": (1.5, 2.0, 2.5),        # symétrique autour de 2 (univers étendu)
}
RATE_TERMS: dict[str, tuple[float, float, float]] = {
    "nul": (-0.1, 0.0, 0.1),       # symétrique autour de 0 (univers étendu)
    "faible": (0.0, 0.1, 0.3),
    "moyen": (0.1, 0.3, 0.6),
    "fort": (0.3, 0.6, 0.9),       # symétrique autour de 0,6 (univers étendu)
}
A_BOUNDS = (0.0, 2.0)
RATE_BOUNDS = (0.0, 1.0)
# Grilles de défuzzification : pas 0,01 et 0,001, symétriques autour de
# chaque centre extrême (0 et 2 ; 0 et 0,6).
A_GRID = np.round(np.linspace(-0.5, 2.5, 301), 10)
RATE_GRID = np.round(np.linspace(-0.1, 0.9, 1001), 10)

# ------------------------------------------------------------------ 27 règles
# (energy, stress, distance) -> (a, taux). Abréviations des commentaires :
# E = energy, S = stress, D = distance.
RULES: tuple[tuple[str, str, str, str, str], ...] = (
    # --- Énergie haute (début de budget) : exploration par défaut.
    ("haut", "bas", "bas", "fort", "faible"),     # R01 progrès mais meute déjà contractée tôt : garder a fort
    ("haut", "bas", "moyen", "fort", "faible"),   # R02 progrès, dispersion moyenne : exploration soutenue
    ("haut", "bas", "haut", "max", "nul"),        # R03 tout début typique : exploration maximale, meutes indépendantes
    ("haut", "moyen", "bas", "max", "moyen"),     # R04 progrès qui ralentit + contraction précoce : relancer, échanger
    ("haut", "moyen", "moyen", "fort", "faible"), # R05 situation intermédiaire : exploration, échange faible
    ("haut", "moyen", "haut", "max", "faible"),   # R06 ralentissement avec loups dispersés : explorer encore
    ("haut", "haut", "bas", "max", "fort"),       # R07 stagnation + effondrement précoce : a maximal, forte migration (P3)
    ("haut", "haut", "moyen", "max", "moyen"),    # R08 stagnation, dispersion moyenne : a maximal, migration moyenne
    ("haut", "haut", "haut", "fort", "moyen"),    # R09 stagnation alors que dispersés : a abaissé d'un cran (P4)
    # --- Énergie moyenne (milieu de budget) : transition.
    ("moyen", "bas", "bas", "moyen", "faible"),   # R10 progrès, meute contractée : a moyen
    ("moyen", "bas", "moyen", "moyen", "faible"), # R11 progrès, dispersion moyenne : a moyen
    ("moyen", "bas", "haut", "faible", "faible"), # R12 progrès mais encore très dispersés à mi-budget : resserrer
    ("moyen", "moyen", "bas", "fort", "moyen"),   # R13 ralentissement + contraction : relance modérée (P3)
    ("moyen", "moyen", "moyen", "moyen", "faible"),  # R14 cas central : a moyen, migration par défaut
    ("moyen", "moyen", "haut", "moyen", "moyen"), # R15 ralentissement, dispersés : a moyen, plus d'échange
    ("moyen", "haut", "bas", "fort", "fort"),     # R16 stagnation + effondrement : relance, forte migration (P3)
    ("moyen", "haut", "moyen", "fort", "moyen"),  # R17 stagnation, dispersion moyenne : relance modérée
    ("moyen", "haut", "haut", "moyen", "moyen"),  # R18 stagnation dispersés : pas de relance (P4)
    # --- Énergie basse (fin de budget) : exploitation par défaut.
    ("bas", "bas", "bas", "nul", "nul"),          # R19 convergence qui progresse : exploitation pure, plus de migration
    ("bas", "bas", "moyen", "nul", "faible"),     # R20 progrès, dispersion moyenne : exploitation
    ("bas", "bas", "haut", "faible", "faible"),   # R21 progrès mais dispersés : exploitation douce
    ("bas", "moyen", "bas", "faible", "faible"),  # R22 ralentissement en fin de budget : a faible
    ("bas", "moyen", "moyen", "faible", "faible"),  # R23 idem, dispersion moyenne
    ("bas", "moyen", "haut", "faible", "moyen"),  # R24 ralentissement dispersés : partager les meilleurs
    ("bas", "haut", "bas", "moyen", "moyen"),     # R25 stagnation + effondrement tardif : relance modérée (P3)
    ("bas", "haut", "moyen", "faible", "moyen"),  # R26 stagnation tardive, dispersion moyenne
    ("bas", "haut", "haut", "faible", "moyen"),   # R27 stagnation tardive dispersés : pas de relance (P4)
)
RULE_NAMES: tuple[str, ...] = tuple(f"R{i + 1:02d}" for i in range(len(RULES)))


def mu_in(x: float) -> np.ndarray:
    """Appartenances (bas, moyen, haut) d'une entrée x (écrêtée à [0, 1])."""
    x = min(1.0, max(0.0, float(x)))
    return np.array([max(0.0, 1.0 - 2.0 * x),
                     max(0.0, 1.0 - abs(x - 0.5) * 2.0),
                     max(0.0, 2.0 * x - 1.0)])


def tri(grid: np.ndarray, left: float, center: float, right: float) -> np.ndarray:
    """Triangle (left, center, right) évalué sur la grille."""
    up = (grid - left) / (center - left)
    down = (right - grid) / (right - center)
    return np.clip(np.minimum(up, down), 0.0, 1.0)


def centroid(grid: np.ndarray, membership: np.ndarray) -> float:
    """Centroïde discret sum(x mu(x)) / sum(mu(x)) ; NaN si mu est nulle partout."""
    s = membership.sum()
    return float((grid * membership).sum() / s) if s > 0 else float("nan")


_TI = {t: i for i, t in enumerate(TERMS_IN)}
_A_NAMES = tuple(A_TERMS)
_R_NAMES = tuple(RATE_TERMS)
_A_MF = np.array([tri(A_GRID, *A_TERMS[n]) for n in _A_NAMES])          # (5, 301)
_R_MF = np.array([tri(RATE_GRID, *RATE_TERMS[n]) for n in _R_NAMES])    # (4, 1001)
_RULE_IDX = np.array([[_TI[e], _TI[s], _TI[d]] for e, s, d, _, _ in RULES])
_RULE_A = np.array([_A_NAMES.index(r[3]) for r in RULES])
_RULE_R = np.array([_R_NAMES.index(r[4]) for r in RULES])


def firing_strengths(energy: float, stress: float, distance: float) -> np.ndarray:
    """Degré d'activation des 27 règles (ET = min), dans l'ordre de RULES."""
    me, ms, md = mu_in(energy), mu_in(stress), mu_in(distance)
    return np.minimum(np.minimum(me[_RULE_IDX[:, 0]], ms[_RULE_IDX[:, 1]]), md[_RULE_IDX[:, 2]])


def _defuzz(w: np.ndarray, rule_term: np.ndarray, mf: np.ndarray, grid: np.ndarray) -> float:
    n_terms = mf.shape[0]
    level = np.zeros(n_terms)
    np.maximum.at(level, rule_term, w)                   # agrégation max par terme
    agg = np.max(np.minimum(level[:, None], mf), axis=0)  # implication min, agrégation max
    return centroid(grid, agg)


def infer(energy: float, stress: float, distance: float) -> tuple[float, float, np.ndarray]:
    """Inférence de Mamdani complète. Renvoie (a, taux, degrés d'activation des 27 règles)."""
    w = firing_strengths(energy, stress, distance)
    a = _defuzz(w, _RULE_A, _A_MF, A_GRID)
    r = _defuzz(w, _RULE_R, _R_MF, RATE_GRID)
    # Filet de sécurité (l'univers étendu garantit déjà les bornes ; testé).
    a = float(np.clip(a, *A_BOUNDS))
    r = float(np.clip(r, *RATE_BOUNDS))
    return a, r, w
