"""Environnement SYNTHÉTIQUE de bandit contextuel « chasse du loup ».

SYNTHÉTIQUE : c'est une SIMULATION jouet. Les tables et les poids ci-dessous
sont choisis à la main pour donner un problème de décision non trivial ; ils
ne sont estimés sur aucune donnée et ne disent RIEN du comportement de vrais
loups. La hiérarchie alpha / beta / delta du GWO est une abstraction
algorithmique (Mech 1999 : une meute sauvage est une famille) ; elle
n'intervient d'ailleurs pas ici.

Modèle (bandit contextuel, PAS un processus de décision markovien)
------------------------------------------------------------------
À chaque tour t, un contexte x_t = (état, énergie, stress) est tiré
i.i.d. (l'action choisie n'influence PAS les contextes suivants) :
- état  ~ catégorielle sur STATES avec les probabilités ``STATE_PROBS`` ;
- énergie ~ U(0, 1) (réserve d'énergie, 1 = repu et reposé) ;
- stress  ~ U(0, 1) (frustration / pression, 1 = maximal) ;
les trois composantes sont indépendantes.

L'agent choisit une action a dans ACTIONS et reçoit SEULEMENT la récompense
de cette action :

    r = W_GAIN * gain(a, x) - W_COST * cout(a, x) - W_RISK * risque(a, x) + bruit,
    bruit ~ N(0, NOISE_SD^2), indépendant de tout le reste.

Partie linéaire (nu = 0) : pour chaque action, l'espérance de r est
EXACTEMENT linéaire dans les variables [one-hot(état) (4), énergie, stress]
utilisées par les agents linéaires (modèle « disjoint » de LinUCB bien
spécifié).

Partie non linéaire, d'intensité nu dans [0, 1] (nu = 1 : environnement
principal). Elle n'est PAS représentable par ces variables, et rien n'est
fait pour qu'un agent linéaire puisse la capturer :
- NL1, seuil d'énergie de l'attaque : le gain de « attaquer » est multiplié
  par (1 - nu) + nu * sigmoide((energie - E_SEUIL) / E_LARGEUR) (une attaque
  sans réserve d'énergie échoue presque toujours) ;
- NL2, risque d'interaction : risque += nu * RISK_NL[a] * stress^2 * (1 - energie)
  (un loup stressé ET épuisé prend des risques disproportionnés).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from loupgris.common import ACTIONS, STATES

N_STATES = len(STATES)
N_ACTIONS = len(ACTIONS)
# Dimension des variables des agents linéaires : one-hot(état) + énergie + stress.
N_FEATURES = N_STATES + 2

# --- Loi des contextes (SYNTHÉTIQUE, hypothèse) ---------------------------
# Probabilités des états repos, recherche, traque, attaque.
STATE_PROBS = np.array([0.30, 0.30, 0.25, 0.15])

# --- Poids explicites de la récompense ------------------------------------
# r = W_GAIN * gain - W_COST * cout - W_RISK * risque.
W_GAIN = 1.0   # 1 unité de gain = valeur d'une proie (ou de la récupération) espérée
W_COST = 0.5   # le coût est une dépense d'énergie ; 1 unité d'énergie vaut 0,5 unité de gain
W_RISK = 1.0   # le risque est une pénalité de blessure espérée, déjà en unités de gain
NOISE_SD = 0.3  # écart-type du bruit gaussien additif sur la récompense observée

# --- Gain : G[état, action] + G0[action] + GE[action] * énergie -------------
# Colonnes : chercher, approcher, encercler, attaquer, se_reposer.
GAIN_TABLE = np.array(
    [
        # repos : seul chercher rapporte un peu (trouver une piste)
        [0.30, 0.05, 0.00, 0.00, 0.00],
        # recherche : chercher puis approcher
        [0.40, 0.30, 0.10, 0.05, 0.00],
        # traque : approcher / encercler / attaquer
        [0.10, 0.45, 0.55, 0.45, 0.00],
        # attaque : l'attaque est l'action la plus payante
        [0.05, 0.25, 0.50, 0.90, 0.00],
    ]
)
# se_reposer : gain de récupération 0,45 * (1 - énergie), quel que soit l'état.
GAIN_INTERCEPT = np.array([0.00, 0.00, 0.00, 0.00, 0.45])
GAIN_ENERGY = np.array([0.15, 0.15, 0.20, 0.35, -0.45])

# --- Coût : C0[action] + CF[action] * (1 - énergie) (fatigue) --------------
COST_BASE = np.array([0.20, 0.15, 0.25, 0.35, 0.02])
COST_FATIGUE = np.array([0.20, 0.15, 0.25, 0.40, 0.00])

# --- Risque : R0[action] + RS[action] * stress (+ part non linéaire) --------
RISK_BASE = np.array([0.00, 0.02, 0.06, 0.12, 0.00])
RISK_STRESS = np.array([0.02, 0.04, 0.08, 0.15, 0.00])

# --- Part non linéaire ------------------------------------------------------
ATTACK = ACTIONS.index("attaquer")
E_SEUIL = 0.40     # NL1 : seuil d'énergie de l'attaque
E_LARGEUR = 0.05   # NL1 : largeur de la sigmoïde (transition quasi abrupte)
RISK_NL = np.array([0.00, 0.10, 0.35, 0.70, 0.00])  # NL2 : stress^2 * (1 - énergie)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))  # forme stable de 1 / (1 + exp(-z))


@dataclass
class Contexts:
    """Suite de contextes : indices d'état (T,), énergie (T,), stress (T,)."""

    state: np.ndarray
    energy: np.ndarray
    stress: np.ndarray

    def __len__(self) -> int:
        return int(self.state.shape[0])

    def __getitem__(self, t: int) -> tuple[int, float, float]:
        return int(self.state[t]), float(self.energy[t]), float(self.stress[t])


def features(state, energy, stress) -> np.ndarray:
    """Variables des agents linéaires : [one-hot(état) (4), énergie, stress].

    Accepte des scalaires (renvoie (6,)) ou des tableaux (renvoie (T, 6)).
    Le one-hot somme à 1 : il joue le rôle de constante, pas de biais séparé.
    """
    s = np.asarray(state, dtype=int)
    e = np.asarray(energy, dtype=float)
    z = np.asarray(stress, dtype=float)
    onehot = np.eye(N_STATES)[s]
    return np.concatenate([onehot, e[..., None], z[..., None]], axis=-1)


@dataclass
class HuntEnv:
    """Bandit contextuel SYNTHÉTIQUE de chasse ; ``nu`` = intensité non linéaire."""

    nu: float = 1.0
    noise_sd: float = NOISE_SD
    state_probs: np.ndarray = field(default_factory=lambda: STATE_PROBS.copy())

    def __post_init__(self) -> None:
        if not 0.0 <= self.nu <= 1.0:
            raise ValueError("nu doit être dans [0, 1]")

    # ----- contextes ------------------------------------------------------
    def sample_contexts(self, rng: np.random.Generator, T: int) -> Contexts:
        state = rng.choice(N_STATES, size=T, p=self.state_probs)
        energy = rng.uniform(0.0, 1.0, size=T)
        stress = rng.uniform(0.0, 1.0, size=T)
        return Contexts(state=state, energy=energy, stress=stress)

    # ----- composantes de la récompense (espérances) ------------------------
    def components(self, state, energy, stress) -> dict[str, np.ndarray]:
        """gain, coût et risque espérés de chaque action, forme (..., 5)."""
        s = np.asarray(state, dtype=int)
        e = np.asarray(energy, dtype=float)[..., None]
        z = np.asarray(stress, dtype=float)[..., None]
        gain = GAIN_TABLE[s] + GAIN_INTERCEPT + GAIN_ENERGY * e
        # NL1 : seuil d'énergie sur le gain de l'attaque.
        mult = np.ones_like(gain)
        mult[..., ATTACK] = (1.0 - self.nu) + self.nu * _sigmoid(
            (e[..., 0] - E_SEUIL) / E_LARGEUR
        )
        gain = gain * mult
        cost = COST_BASE + COST_FATIGUE * (1.0 - e)
        risk = RISK_BASE + RISK_STRESS * z
        # NL2 : interaction stress^2 x fatigue.
        risk = risk + self.nu * RISK_NL * z**2 * (1.0 - e)
        return {"gain": gain, "cost": cost, "risk": risk}

    def mean_rewards(self, state, energy, stress) -> np.ndarray:
        """Espérance de la récompense de chaque action, forme (..., 5)."""
        c = self.components(state, energy, stress)
        return W_GAIN * c["gain"] - W_COST * c["cost"] - W_RISK * c["risk"]

    def mean_rewards_ctx(self, ctx: Contexts) -> np.ndarray:
        return self.mean_rewards(ctx.state, ctx.energy, ctx.stress)

    # ----- tirages -----------------------------------------------------------
    def sample_noise(self, rng: np.random.Generator, T: int) -> np.ndarray:
        """Bruit (T, 5) ; tiré pour TOUTES les actions afin d'apparier les agents
        (même bruit à graine égale), mais chaque agent ne voit que celui de
        l'action qu'il choisit."""
        return rng.normal(0.0, self.noise_sd, size=(T, N_ACTIONS))

    def sample_reward(self, rng: np.random.Generator, state: int, energy: float,
                      stress: float, action: int) -> float:
        """Une récompense bruitée pour une action (usage unitaire / tests)."""
        mu = self.mean_rewards(state, energy, stress)[action]
        return float(mu + rng.normal(0.0, self.noise_sd))
