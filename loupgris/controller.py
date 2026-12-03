"""Contrôleurs des paramètres (a, taux de migration) du GWO multi-meutes.

Contrat (``loupgris.common.Controller``) : ``reset()`` puis, à chaque
itération, ``step(energy, stress, distance) -> (a dans [0, 2], taux dans [0, 1])``.
Branchement : ``multipack_optimize(..., controller=FuzzyController())``.

Deux variantes (ablation de la phase 2, results/control/NOTES.md) :

- ``FuzzyController`` : le flou de Mamdani seul (``loupgris.fuzzy``), sur les
  entrées brutes.
- ``HMMFuzzyController`` : un HMM gaussien à 4 états STATES = repos,
  recherche, traque, attaque filtre CAUSALEMENT les indicateurs (stress,
  distance) ; le flou reçoit, à la place des valeurs brutes, leur espérance
  sous la croyance filtrée P(état_t | observations_1..t) :
      stress~ = sum_k b_t(k) mu_k(stress),  distance~ = sum_k b_t(k) mu_k(distance).
  L'énergie (déterministe) passe telle quelle. Les 27 règles sont les mêmes :
  la seule différence entre les deux variantes est le filtre HMM.

AVERTISSEMENT (à reprendre dans les NOTES et les figures) : le HMM du
contrôleur a des paramètres FIXÉS A PRIORI, choisis à la main ci-dessous.
Les noms des états sont une ANALOGIE algorithmique avec les phases d'une
chasse ; ce HMM n'est PAS appris sur des loups et n'est validé par AUCUNE
donnée réelle. Il ne doit pas être confondu avec le HMM des « régimes de
mouvement » ajusté sur les données GPS Latham (experiments/run_control.py),
qui, lui, ne porte aucune étiquette de chasse.
"""

from __future__ import annotations

import numpy as np

from loupgris.common import STATES
from loupgris.fuzzy import RULES, infer
from loupgris.hmm import HMMFilter

# --------------------------------------------- HMM du contrôleur (A PRIORI)
# Observation : o_t = (stress, distance), telles que fournies par l'optimiseur.
# Moyennes d'émission par état (stress, distance) — choix a priori, analogie :
#   repos     : stagnation, meute resserrée (on « se repose » sur place)
#   recherche : progrès, loups très dispersés (exploration du territoire)
#   traque    : progrès, dispersion intermédiaire (approche)
#   attaque   : progrès, meute très resserrée autour de l'alpha (exploitation)
CTRL_MEANS = np.array([
    [0.90, 0.10],   # repos
    [0.20, 0.90],   # recherche
    [0.20, 0.40],   # traque
    [0.10, 0.05],   # attaque
])
# Écart-type 0,25 sur chaque coordonnée (les entrées vivent dans [0, 1] ;
# le stress est discret par pas de 0,1). Choix a priori, non réglé.
CTRL_VARIANCES = np.full((4, 2), 0.25 ** 2)
# Transitions (ligne = état en t-1, colonne = état en t), diagonale 0,90 :
# durée moyenne de séjour 10 itérations (= fenêtre du stress). Cycle
# privilégié recherche -> traque -> attaque -> repos -> recherche ; volontairement
# NON symétrique.
CTRL_A = np.array([
    #  repos recherche traque attaque
    [0.90, 0.08, 0.01, 0.01],   # depuis repos : on repart surtout en recherche
    [0.01, 0.90, 0.08, 0.01],   # depuis recherche : vers traque
    [0.01, 0.04, 0.90, 0.05],   # depuis traque : vers attaque (ou retour en recherche)
    [0.05, 0.01, 0.04, 0.90],   # depuis attaque : vers repos
])
# État initial : on commence en recherche (début d'optimisation).
CTRL_PI = np.array([0.05, 0.85, 0.05, 0.05])
assert len(STATES) == CTRL_A.shape[0] == CTRL_MEANS.shape[0]


class FuzzyController:
    """Flou de Mamdani seul. Tient des compteurs d'activation des 27 règles.

    Compteurs (remis à zéro par ``reset``) : n_steps, n_active[r] (nombre de
    pas où la règle r a un degré > 0), sum_strength[r], n_dominant[r]
    (nombre de pas où r a le plus fort degré ; ex aequo partagés).
    """

    name = "Flou"

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        R = len(RULES)
        self.n_steps = 0
        self.n_active = np.zeros(R, dtype=int)
        self.sum_strength = np.zeros(R)
        self.n_dominant = np.zeros(R)
        self.last_inputs = (np.nan, np.nan, np.nan)

    def _fuzzy(self, energy: float, stress: float, distance: float) -> tuple[float, float]:
        a, rate, w = infer(energy, stress, distance)
        self.n_steps += 1
        self.n_active += w > 0
        self.sum_strength += w
        top = w == w.max()
        self.n_dominant += top / top.sum()
        self.last_inputs = (energy, stress, distance)
        return a, rate

    def step(self, energy: float, stress: float, distance: float) -> tuple[float, float]:
        return self._fuzzy(energy, stress, distance)

    def activation(self) -> dict[str, np.ndarray]:
        n = max(1, self.n_steps)
        return {"frac_active": self.n_active / n, "mean_strength": self.sum_strength / n,
                "frac_dominant": self.n_dominant / n}


class HMMFuzzyController(FuzzyController):
    """HMM a priori (filtre causal) + flou. Voir l'avertissement du module.

    Compteurs supplémentaires : occupation[k] = nombre de pas où l'état k a la
    plus forte probabilité filtrée ; sum_belief[k] = somme des croyances.
    """

    name = "HMM + flou"

    def __init__(self, pi=CTRL_PI, A=CTRL_A, means=CTRL_MEANS, variances=CTRL_VARIANCES) -> None:
        self.filter = HMMFilter(pi, A, means, variances)
        super().__init__()

    def reset(self) -> None:
        super().reset()
        self.filter.reset()
        K = self.filter.A.shape[0]
        self.occupation = np.zeros(K, dtype=int)
        self.sum_belief = np.zeros(K)
        self.belief = None

    def step(self, energy: float, stress: float, distance: float) -> tuple[float, float]:
        obs = np.array([min(1.0, max(0.0, stress)), min(1.0, max(0.0, distance))])
        b = self.filter.update(obs)                     # P(état_t | o_1..o_t) : causal
        self.belief = b
        self.occupation[int(np.argmax(b))] += 1
        self.sum_belief += b
        s_t, d_t = b @ self.filter.means                # espérance sous la croyance
        return self._fuzzy(energy, float(s_t), float(d_t))
