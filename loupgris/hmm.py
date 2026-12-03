"""HMM gaussien (émissions gaussiennes diagonales) écrit avec numpy.

Ce module est GÉNÉRIQUE : il ne contient aucun paramètre « de loup ». Il sert
à deux usages distincts qu'il ne faut jamais confondre (voir CLAUDE.md) :

1. HMM du CONTRÔLEUR (``loupgris.controller``) : états STATES = repos,
   recherche, traque, attaque ; paramètres FIXÉS A PRIORI à la main. C'est
   une ANALOGIE algorithmique : il n'est ni appris sur des loups ni validé par
   des données réelles.
2. HMM des « régimes de mouvement » appris sur les données GPS réelles
   (Latham Alberta) par Baum-Welch (``experiments/run_control.py``) : les
   régimes y sont décrits par leurs statistiques, sans étiquette de chasse.

Modèle
------
z_1 ~ pi, z_t | z_{t-1} ~ A[z_{t-1}, :] (A[i, j] = P(z_t = j | z_{t-1} = i),
lignes sommant à 1), x_t | z_t = k ~ N(means[k], diag(variances[k])).

Observations manquantes : une coordonnée NaN est MARGINALISÉE (sa densité
n'entre pas dans b_k(x_t)) ; une ligne entièrement NaN n'apporte aucune
information (b_k = 1 pour tout k). C'est ce qui permet de traiter l'angle de
virage des pas très courts (bruit GPS) comme manquant sans casser la
séquence.

Stabilité numérique
-------------------
Forward-backward « à mise à l'échelle » (Rabiner 1989, § V.A) : à chaque t,
alpha_t est renormalisé (somme 1) et le facteur c_t est conservé ;
log L = sum_t log c_t. Les émissions sont calculées en log puis décalées par
leur maximum en t (le décalage m_t est rajouté à log L), ce qui évite tout
dépassement inférieur même pour des observations très improbables. Viterbi
est en log.

Filtrage causal : ``filter_probs`` renvoie P(z_t | x_1..x_t), qui n'utilise
AUCUNE observation après t (c'est l'alpha normalisé de la passe avant).
``HMMFilter`` fait la même chose en ligne, une observation à la fois.

Baum-Welch : EM pour plusieurs séquences indépendantes (jamais enchaînées),
plusieurs initialisations aux graines documentées
(``np.random.default_rng((seed, i))`` pour l'initialisation i), plancher de
variance (contrainte du pas M, qui préserve la croissance de la vraisemblance :
pour une variance gaussienne, le maximiseur contraint de la vraisemblance
complétée est max(variance empirique pondérée, plancher)).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

LOG_2PI = float(np.log(2.0 * np.pi))


# ----------------------------------------------------------------- émissions
def log_emission(X: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    """log b_k(x_t) pour une séquence X (T, d) ; renvoie (T, K).

    Gaussienne diagonale ; les coordonnées NaN sont marginalisées (ignorées).
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    means = np.atleast_2d(np.asarray(means, dtype=float))
    variances = np.atleast_2d(np.asarray(variances, dtype=float))
    obs = ~np.isnan(X)                                   # (T, d)
    Xz = np.where(obs, X, 0.0)
    diff2 = (Xz[:, None, :] - means[None, :, :]) ** 2    # (T, K, d)
    term = -0.5 * (LOG_2PI + np.log(variances)[None, :, :] + diff2 / variances[None, :, :])
    term = np.where(obs[:, None, :], term, 0.0)
    return term.sum(axis=2)


# ------------------------------------------------------------ forward-backward
def forward_scaled(pi: np.ndarray, A: np.ndarray, logB: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Passe avant mise à l'échelle.

    Renvoie (alpha_hat (T, K) avec alpha_hat[t] = P(z_t | x_1..t),
    log_c (T,) avec log_c[t] = log P(x_t | x_1..t-1), loglik = sum log_c).
    """
    pi = np.asarray(pi, dtype=float)
    A = np.asarray(A, dtype=float)
    T, K = logB.shape
    m = logB.max(axis=1)
    B = np.exp(logB - m[:, None])                        # max 1 par ligne
    alpha = np.empty((T, K))
    log_c = np.empty(T)
    pred = pi
    for t in range(T):
        if t > 0:
            pred = alpha[t - 1] @ A                     # sum_i alpha_i A[i, j]
        v = pred * B[t]
        s = v.sum()
        alpha[t] = v / s
        log_c[t] = np.log(s) + m[t]
    return alpha, log_c, float(log_c.sum())


def backward_scaled(A: np.ndarray, logB: np.ndarray, log_c: np.ndarray) -> np.ndarray:
    """Passe arrière mise à l'échelle par les mêmes c_t que la passe avant.

    beta_hat[t] = P(x_{t+1..T} | z_t) / P(x_{t+1..T} | x_1..t).
    """
    A = np.asarray(A, dtype=float)
    T, K = logB.shape
    m = logB.max(axis=1)
    B = np.exp(logB - m[:, None])
    c = np.exp(log_c - m)                               # c_t / exp(m_t), cohérent avec B
    beta = np.empty((T, K))
    beta[T - 1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[t] = (A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
    return beta


def posteriors(pi, A, logB) -> tuple[np.ndarray, np.ndarray, float]:
    """gamma (T, K) = P(z_t | x_1..T) et xi_sum (K, K) = sum_t P(z_t=i, z_t+1=j | x)."""
    A = np.asarray(A, dtype=float)
    alpha, log_c, ll = forward_scaled(pi, A, logB)
    beta = backward_scaled(A, logB, log_c)
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    T, K = logB.shape
    xi_sum = np.zeros((K, K))
    if T > 1:
        m = logB.max(axis=1)
        B = np.exp(logB - m[:, None])
        c = np.exp(log_c - m)
        # xi_t(i, j) = alpha_t(i) A(i, j) b_j(x_t+1) beta_t+1(j) / c_t+1
        w = (B[1:] * beta[1:]) / c[1:, None]            # (T-1, K)
        xi_sum = A * (alpha[:-1].T @ w)
    return gamma, xi_sum, ll


def loglik(pi, A, logB) -> float:
    return forward_scaled(pi, A, logB)[2]


def filter_probs(pi, A, logB) -> np.ndarray:
    """Filtrage CAUSAL : ligne t = P(z_t | x_1..x_t). N'utilise rien après t."""
    return forward_scaled(pi, A, logB)[0]


def viterbi(pi, A, logB) -> tuple[np.ndarray, float]:
    """Chemin d'états le plus probable (en log). Renvoie (chemin (T,), log P(chemin, x))."""
    with np.errstate(divide="ignore"):
        lpi = np.log(np.asarray(pi, dtype=float))
        lA = np.log(np.asarray(A, dtype=float))
    T, K = logB.shape
    delta = lpi + logB[0]
    psi = np.zeros((T, K), dtype=int)
    for t in range(1, T):
        cand = delta[:, None] + lA                      # cand[i, j] : venir de i vers j
        psi[t] = np.argmax(cand, axis=0)
        delta = cand[psi[t], np.arange(K)] + logB[t]
    path = np.empty(T, dtype=int)
    path[T - 1] = int(np.argmax(delta))
    for t in range(T - 1, 0, -1):
        path[t - 1] = psi[t, path[t]]
    return path, float(delta[path[T - 1]])


# -------------------------------------------------------------- filtre en ligne
class HMMFilter:
    """Filtre causal en ligne : ``reset()`` puis ``update(x_t) -> P(z_t | x_1..t)``.

    Mathématiquement identique à ``filter_probs`` (testé).
    """

    def __init__(self, pi, A, means, variances):
        self.pi = np.asarray(pi, dtype=float)
        self.A = np.asarray(A, dtype=float)
        self.means = np.atleast_2d(np.asarray(means, dtype=float))
        self.variances = np.atleast_2d(np.asarray(variances, dtype=float))
        self.reset()

    def reset(self) -> None:
        self.belief: np.ndarray | None = None

    def update(self, x) -> np.ndarray:
        lb = log_emission(np.atleast_2d(np.asarray(x, dtype=float)), self.means, self.variances)[0]
        pred = self.pi if self.belief is None else self.belief @ self.A
        v = pred * np.exp(lb - lb.max())
        self.belief = v / v.sum()
        return self.belief.copy()


# ---------------------------------------------------------------- modèle + EM
@dataclass
class GaussianHMM:
    """HMM gaussien diagonal. Paramètres : pi (K,), A (K, K), means (K, d), variances (K, d)."""

    pi: np.ndarray
    A: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    loglik_history: list[float] = field(default_factory=list)
    converged: bool = False
    n_iter: int = 0
    init_index: int = -1

    @property
    def K(self) -> int:
        return int(self.A.shape[0])

    @property
    def d(self) -> int:
        return int(self.means.shape[1])

    def n_params(self) -> int:
        """Paramètres libres : (K-1) + K(K-1) + K d (moyennes) + K d (variances)."""
        K, d = self.K, self.d
        return (K - 1) + K * (K - 1) + 2 * K * d

    def logB(self, X) -> np.ndarray:
        return log_emission(X, self.means, self.variances)

    def score(self, sequences: Sequence[np.ndarray]) -> float:
        """Log-vraisemblance totale de séquences INDÉPENDANTES (somme)."""
        return float(self.score_each(sequences).sum())

    def score_each(self, sequences) -> np.ndarray:
        """Log-vraisemblance de chaque séquence (vectorisé, voir ``Packed``)."""
        P = sequences if isinstance(sequences, Packed) else Packed(sequences)
        out = np.empty(P.n_seq)
        for idx, X, mask in P.groups:
            N, T, d = X.shape
            logB = log_emission(X.reshape(N * T, d), self.means, self.variances).reshape(N, T, -1)
            out[idx] = posteriors_batch(self.pi, self.A, logB, mask)[2]
        return out

    def viterbi(self, X):
        return viterbi(self.pi, self.A, self.logB(X))

    def filter(self, X):
        return filter_probs(self.pi, self.A, self.logB(X))

    def smooth(self, X):
        return posteriors(self.pi, self.A, self.logB(X))[0]

    def sample(self, T: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        z = np.empty(T, dtype=int)
        z[0] = rng.choice(self.K, p=self.pi)
        for t in range(1, T):
            z[t] = rng.choice(self.K, p=self.A[z[t - 1]])
        X = self.means[z] + rng.standard_normal((T, self.d)) * np.sqrt(self.variances[z])
        return X, z


class Packed:
    """Séquences indépendantes regroupées par classe de longueur (puissances
    de 2) et complétées par des NaN : chaque groupe est un tableau (N_g, T_g, d).

    Une ligne de remplissage (toute NaN) a b_k = 1 pour tout k, donc c_t = 1
    et beta = 1 : elle ne change ni la vraisemblance ni les postérieures des
    vraies positions. Le masque (N_g, T_g) exclut le remplissage des
    statistiques du pas M ; une transition t -> t+1 n'est comptée que si t+1
    est une vraie position. Les séquences ne sont JAMAIS enchaînées.
    Le regroupement par longueur limite le remplissage (beaucoup de segments
    courts, quelques longs) ; il ne change aucun résultat.
    """

    def __init__(self, sequences: Sequence[np.ndarray]):
        seqs = [np.atleast_2d(np.asarray(X, dtype=float)) for X in sequences]
        if not seqs or min(len(X) for X in seqs) < 1:
            raise ValueError("séquences vides")
        self.n_seq = len(seqs)
        lengths = np.array([len(X) for X in seqs])
        d = seqs[0].shape[1]
        cls = np.ceil(np.log2(lengths)).astype(int)
        self.groups = []                                  # (indices, X, mask)
        for c in np.unique(cls):
            idx = np.flatnonzero(cls == c)
            T = int(lengths[idx].max())
            X = np.full((idx.size, T, d), np.nan)
            for r, i in enumerate(idx):
                X[r, : lengths[i]] = seqs[i]
            mask = np.arange(T)[None, :] < lengths[idx][:, None]
            self.groups.append((idx, X, mask))


def posteriors_batch(pi, A, logB: np.ndarray, mask: np.ndarray):
    """Forward-backward mis à l'échelle, vectorisé sur N séquences.

    logB : (N, T, K) avec 0 sur le remplissage. Renvoie (gamma (N, T, K),
    xi_sum (K, K) sommé sur les vraies transitions, loglik (N,))."""
    pi = np.asarray(pi, dtype=float)
    A = np.asarray(A, dtype=float)
    N, T, K = logB.shape
    m = logB.max(axis=2)
    B = np.exp(logB - m[:, :, None])
    alpha = np.empty((N, T, K))
    c = np.empty((N, T))
    pred = np.broadcast_to(pi, (N, K))
    for t in range(T):
        if t > 0:
            pred = alpha[:, t - 1] @ A
        v = pred * B[:, t]
        c[:, t] = v.sum(axis=1)
        alpha[:, t] = v / c[:, t, None]
    beta = np.empty((N, T, K))
    beta[:, T - 1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[:, t] = ((B[:, t + 1] * beta[:, t + 1]) @ A.T) / c[:, t + 1, None]
    gamma = alpha * beta
    gamma /= gamma.sum(axis=2, keepdims=True)
    xi_sum = np.zeros((K, K))
    if T > 1:
        w = (B[:, 1:] * beta[:, 1:]) / c[:, 1:, None]           # (N, T-1, K)
        w = w * mask[:, 1:, None]
        xi_sum = A * np.einsum("nti,ntj->ij", alpha[:, :-1], w)
    ll = (np.log(c) + m).sum(axis=1)
    return gamma, xi_sum, ll


def _em_step(model: GaussianHMM, sequences, min_var: float) -> float:
    """Une itération EM ; met le modèle à jour en place ; renvoie la log-vraisemblance
    AVANT la mise à jour (celle des paramètres courants)."""
    P = sequences if isinstance(sequences, Packed) else Packed(sequences)
    K, d = model.K, model.d
    pi_acc = np.zeros(K)
    xi_sum = np.zeros((K, K))
    w_sum = np.zeros((K, d))
    x_sum = np.zeros((K, d))
    x2_sum = np.zeros((K, d))
    total = 0.0
    for _, X, mask in P.groups:
        N, T, _ = X.shape
        logB = log_emission(X.reshape(N * T, d), model.means, model.variances).reshape(N, T, K)
        gamma, xi, ll = posteriors_batch(model.pi, model.A, logB, mask)
        total += float(ll.sum())
        xi_sum += xi
        pi_acc += gamma[:, 0].sum(axis=0)
        g = gamma * mask[:, :, None]                            # (N, T, K)
        obs = ~np.isnan(X)
        Xz = np.where(obs, X, 0.0)
        w_sum += np.einsum("ntk,ntd->kd", g, obs.astype(float))
        x_sum += np.einsum("ntk,ntd->kd", g, Xz)
        x2_sum += np.einsum("ntk,ntd->kd", g, Xz * Xz)
    model.pi = pi_acc / pi_acc.sum()
    rows = xi_sum.sum(axis=1, keepdims=True)
    newA = np.where(rows > 0, xi_sum / np.where(rows > 0, rows, 1.0), model.A)
    model.A = newA / newA.sum(axis=1, keepdims=True)
    safe = np.maximum(w_sum, 1e-300)
    mu = np.where(w_sum > 0, x_sum / safe, model.means)
    var = np.where(w_sum > 0, x2_sum / safe - mu * mu, model.variances)
    model.means = mu
    model.variances = np.maximum(var, min_var)
    return total


def _init_params(sequences, K: int, rng: np.random.Generator, min_var: float) -> GaussianHMM:
    """Initialisation : moyennes = K observations complètes tirées au hasard
    (choix type k-means++ : chaque nouveau centre tiré avec probabilité
    proportionnelle à la distance² au plus proche centre déjà choisi),
    variances = variance globale, A = 0.8 sur la diagonale + bruit Dirichlet,
    pi uniforme."""
    Xall = np.concatenate([np.atleast_2d(X) for X in sequences], axis=0)
    full = Xall[~np.isnan(Xall).any(axis=1)]
    if full.shape[0] < K:
        full = np.where(np.isnan(Xall), np.nanmean(Xall, axis=0), Xall)
    gvar = np.nanvar(Xall, axis=0)
    gvar = np.maximum(gvar, min_var)
    centers = [full[rng.integers(full.shape[0])]]
    for _ in range(1, K):
        d2 = np.min([np.sum((full - c) ** 2 / gvar, axis=1) for c in centers], axis=0)
        p = d2 / d2.sum() if d2.sum() > 0 else None
        centers.append(full[rng.choice(full.shape[0], p=p)])
    means = np.array(centers, dtype=float)
    variances = np.tile(gvar, (K, 1))
    A = 0.8 * np.eye(K) + 0.2 * rng.dirichlet(np.ones(K), size=K)
    A /= A.sum(axis=1, keepdims=True)
    return GaussianHMM(pi=np.full(K, 1.0 / K), A=A, means=means, variances=variances)


def baum_welch(sequences: Sequence[np.ndarray], K: int, seed: int = 0, n_init: int = 10,
               max_iter: int = 300, tol: float = 1e-6, min_var: float = 1e-3,
               init: GaussianHMM | None = None) -> tuple[GaussianHMM, list[GaussianHMM]]:
    """Baum-Welch (EM) sur des séquences indépendantes, plusieurs initialisations.

    Graines : l'initialisation i (0 <= i < n_init) utilise
    ``np.random.default_rng((seed, i))``. Arrêt quand le gain relatif de
    log-vraisemblance devient < tol (|gain| <= tol * max(1, |ll|)) ou après
    max_iter itérations. Si ``init`` est fourni, une seule exécution part de
    ces paramètres (copiés).

    ``loglik_history[j]`` = log-vraisemblance des paramètres après j pas M
    (j = 0 : initialisation), donc non décroissante (propriété de l'EM, testée).

    Renvoie (meilleur modèle selon la log-vraisemblance d'entraînement finale,
    liste de tous les modèles ajustés).
    """
    seqs = [np.atleast_2d(np.asarray(X, dtype=float)) for X in sequences if len(X) > 0]
    if not seqs:
        raise ValueError("aucune séquence non vide")
    packed = Packed(seqs)
    fits = []
    starts = ([init] if init is not None else
              [_init_params(seqs, K, np.random.default_rng((seed, i)), min_var) for i in range(n_init)])
    for i, m0 in enumerate(starts):
        model = GaussianHMM(pi=m0.pi.copy(), A=m0.A.copy(), means=m0.means.copy(),
                            variances=np.maximum(m0.variances.copy(), min_var))
        model.init_index = i
        hist = []
        for it in range(max_iter):
            ll = _em_step(model, packed, min_var)
            hist.append(ll)
            if it > 0 and abs(hist[-1] - hist[-2]) <= tol * max(1.0, abs(hist[-1])):
                model.converged = True
                break
        hist.append(model.score(packed))                # ll des paramètres finaux
        model.loglik_history = hist
        model.n_iter = len(hist) - 1
        fits.append(model)
    best = max(fits, key=lambda m: m.loglik_history[-1])
    return best, fits


def bic(loglik_value: float, n_params: int, n_obs: int) -> float:
    """BIC = -2 log L + p log n (plus petit = meilleur)."""
    return float(-2.0 * loglik_value + n_params * np.log(n_obs))
