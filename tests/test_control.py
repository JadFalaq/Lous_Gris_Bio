"""Tests du module contrôle (HMM gaussien, flou de Mamdani, contrôleurs).

Principe : on vérifie la DÉFINITION (énumération brute des chemins d'états,
densités recalculées avec scipy, centroïdes calculés à la main, table de
règles écrite à partir de la spécification), jamais une copie du code.
Toutes les données de ces tests sont SYNTHÉTIQUES.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from loupgris import fuzzy
from loupgris.benchmarks import make_benchmark
from loupgris.common import STATES
from loupgris.controller import CTRL_A, CTRL_MEANS, CTRL_PI, CTRL_VARIANCES, FuzzyController, HMMFuzzyController
from loupgris.gwo import multipack_optimize
from loupgris.hmm import (GaussianHMM, HMMFilter, baum_welch, bic, filter_probs, forward_scaled, log_emission,
                          loglik, posteriors, viterbi)


# ======================================================================
# Petit cas de référence et énumération brute
# ======================================================================
def small_case(T=5, seed=0, with_nan=False):
    """HMM à 3 états, observations 2D, A franchement NON symétrique."""
    rng = np.random.default_rng(seed)
    pi = np.array([0.5, 0.3, 0.2])
    A = np.array([[0.7, 0.2, 0.1],
                  [0.05, 0.6, 0.35],
                  [0.4, 0.1, 0.5]])
    means = np.array([[0.0, 1.0], [2.0, -1.0], [-1.5, 0.5]])
    variances = np.array([[1.0, 0.5], [0.7, 1.2], [2.0, 0.3]])
    X = rng.normal(0.0, 1.5, size=(T, 2))
    if with_nan:
        X[1, 0] = np.nan
        X[3, :] = np.nan
    return pi, A, means, variances, X


def emission_by_hand(x, mean, var):
    """Produit des densités normales 1D (scipy), coordonnées NaN ignorées."""
    p = 1.0
    for j in range(len(x)):
        if not np.isnan(x[j]):
            p *= norm.pdf(x[j], loc=mean[j], scale=np.sqrt(var[j]))
    return p


def brute_joint(pi, A, means, variances, X):
    """Dictionnaire chemin -> P(chemin, X) par énumération de tous les K^T chemins."""
    K, T = len(pi), len(X)
    b = np.array([[emission_by_hand(X[t], means[k], variances[k]) for k in range(K)] for t in range(T)])
    out = {}
    for path in itertools.product(range(K), repeat=T):
        p = pi[path[0]] * b[0, path[0]]
        for t in range(1, T):
            p *= A[path[t - 1], path[t]] * b[t, path[t]]
        out[path] = p
    return out


@pytest.mark.parametrize("with_nan", [False, True])
def test_emission_matches_scipy(with_nan):
    pi, A, means, variances, X = small_case(with_nan=with_nan)
    lb = log_emission(X, means, variances)
    for t in range(len(X)):
        for k in range(3):
            assert np.exp(lb[t, k]) == pytest.approx(emission_by_hand(X[t], means[k], variances[k]), rel=1e-10)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("with_nan", [False, True])
def test_forward_loglik_vs_brute(seed, with_nan):
    pi, A, means, variances, X = small_case(T=6, seed=seed, with_nan=with_nan)
    joint = brute_joint(pi, A, means, variances, X)
    total = sum(joint.values())
    ll = loglik(pi, A, log_emission(X, means, variances))
    assert ll == pytest.approx(np.log(total), abs=1e-10)


@pytest.mark.parametrize("seed", [0, 3])
def test_filter_vs_brute_on_prefixes(seed):
    """P(z_t | x_1..t) = somme sur les chemins de longueur t, normalisée."""
    pi, A, means, variances, X = small_case(T=5, seed=seed)
    filt = filter_probs(pi, A, log_emission(X, means, variances))
    for t in range(1, len(X) + 1):
        joint = brute_joint(pi, A, means, variances, X[:t])
        p = np.zeros(3)
        for path, v in joint.items():
            p[path[-1]] += v
        np.testing.assert_allclose(filt[t - 1], p / p.sum(), atol=1e-12)
        assert filt[t - 1].sum() == pytest.approx(1.0)


@pytest.mark.parametrize("seed", [0, 4])
def test_smoothing_and_pair_marginals_vs_brute(seed):
    pi, A, means, variances, X = small_case(T=5, seed=seed)
    joint = brute_joint(pi, A, means, variances, X)
    total = sum(joint.values())
    T = len(X)
    gamma_b = np.zeros((T, 3))
    xi_b = np.zeros((3, 3))
    for path, v in joint.items():
        for t in range(T):
            gamma_b[t, path[t]] += v / total
        for t in range(T - 1):
            xi_b[path[t], path[t + 1]] += v / total
    gamma, xi_sum, _ = posteriors(pi, A, log_emission(X, means, variances))
    np.testing.assert_allclose(gamma, gamma_b, atol=1e-12)
    np.testing.assert_allclose(xi_sum, xi_b, atol=1e-12)


@pytest.mark.parametrize("seed", [0, 1, 2, 5])
@pytest.mark.parametrize("with_nan", [False, True])
def test_viterbi_vs_brute(seed, with_nan):
    pi, A, means, variances, X = small_case(T=6, seed=seed, with_nan=with_nan)
    joint = brute_joint(pi, A, means, variances, X)
    best_path = max(joint, key=joint.get)
    path, lp = viterbi(pi, A, log_emission(X, means, variances))
    assert tuple(path) == best_path
    assert lp == pytest.approx(np.log(joint[best_path]), abs=1e-10)


def test_viterbi_backtracking_needs_revision():
    """Cas construit à la main où le meilleur état final n'est PAS le meilleur
    état intermédiaire « glouton » : un Viterbi sans retour arrière correct échoue.

    2 états, transitions interdites 0 -> 1. x_1 favorise un peu l'état 1, x_2
    favorise fortement l'état 1 ; meilleur chemin (1, 1)."""
    pi = np.array([0.6, 0.4])
    A = np.array([[1.0 - 1e-12, 1e-12], [0.5, 0.5]])
    logB = np.log(np.array([[0.3, 0.35], [0.01, 0.9]]))
    path, _ = viterbi(pi, A, logB)
    # chemins : (0,0)=.6*.3*1*.01 ; (1,1)=.4*.35*.5*.9=.063 ; (1,0)=.4*.35*.5*.01 ; (0,1)~0
    assert tuple(path) == (1, 1)


def test_long_sequence_closed_form_no_underflow():
    """Si toutes les lignes de A valent pi, les états sont i.i.d. et
    log L = sum_t log sum_k pi_k b_k(x_t) (forme close). T = 5000 avec des
    observations improbables : une passe avant non renormalisée sous-déborde."""
    rng = np.random.default_rng(7)
    pi = np.array([0.2, 0.5, 0.3])
    A = np.tile(pi, (3, 1))
    means = np.array([[0.0], [3.0], [-4.0]])
    variances = np.array([[1.0], [0.5], [2.0]])
    X = rng.normal(0, 6, size=(5000, 1))
    dens = np.stack([norm.pdf(X[:, 0], means[k, 0], np.sqrt(variances[k, 0])) for k in range(3)], axis=1)
    with np.errstate(divide="ignore"):
        expected = np.sum(np.log(np.maximum(dens @ pi, 1e-320)))
    ll = loglik(pi, A, log_emission(X, means, variances))
    assert np.isfinite(ll)
    # forme close en log pour les termes sous-débordés
    lb = log_emission(X, means, variances) + np.log(pi)
    m = lb.max(axis=1)
    expected = float(np.sum(m + np.log(np.exp(lb - m[:, None]).sum(axis=1))))
    assert ll == pytest.approx(expected, rel=1e-10)


def test_single_state_loglik_is_sum_of_log_densities():
    X = np.random.default_rng(1).normal(size=(300, 2)) * 10
    ll = loglik(np.array([1.0]), np.array([[1.0]]), log_emission(X, np.array([[1.0, -2.0]]), np.array([[2.0, 0.5]])))
    expected = norm.logpdf(X[:, 0], 1.0, np.sqrt(2.0)).sum() + norm.logpdf(X[:, 1], -2.0, np.sqrt(0.5)).sum()
    assert ll == pytest.approx(expected, rel=1e-12)


# ======================================================================
# Filtrage causal
# ======================================================================
def test_filter_is_causal_future_changes_do_not_alter_past():
    pi, A, means, variances, X = small_case(T=40, seed=11)
    f1 = filter_probs(pi, A, log_emission(X, means, variances))
    for t0 in (0, 10, 25, 39):
        X2 = X.copy()
        X2[t0 + 1:] = np.random.default_rng(t0).normal(0, 50, size=X2[t0 + 1:].shape)
        f2 = filter_probs(pi, A, log_emission(X2, means, variances))
        np.testing.assert_array_equal(f1[: t0 + 1], f2[: t0 + 1])
    # contrôle : le LISSAGE, lui, dépend du futur (le test ci-dessus a du sens)
    g1 = posteriors(pi, A, log_emission(X, means, variances))[0]
    X2 = X.copy()
    X2[11:] += 30.0
    g2 = posteriors(pi, A, log_emission(X2, means, variances))[0]
    assert not np.allclose(g1[:10], g2[:10])


def test_online_filter_equals_batch_filter():
    pi, A, means, variances, X = small_case(T=50, seed=3, with_nan=False)
    batch = filter_probs(pi, A, log_emission(X, means, variances))
    flt = HMMFilter(pi, A, means, variances)
    online = np.array([flt.update(x) for x in X])
    np.testing.assert_allclose(online, batch, atol=1e-12)
    flt.reset()
    np.testing.assert_allclose(flt.update(X[0]), batch[0], atol=1e-12)


# ======================================================================
# Baum-Welch
# ======================================================================
def synthetic_model():
    """HMM SYNTHÉTIQUE connu (3 états bien séparés, transitions non symétriques)."""
    return GaussianHMM(pi=np.array([0.6, 0.3, 0.1]),
                       A=np.array([[0.90, 0.07, 0.03], [0.10, 0.85, 0.05], [0.05, 0.15, 0.80]]),
                       means=np.array([[-3.0, 0.0], [0.0, 2.0], [3.0, -1.0]]),
                       variances=np.array([[0.5, 0.4], [0.3, 0.6], [0.8, 0.2]]))


def test_baum_welch_loglik_non_decreasing():
    true = synthetic_model()
    rng = np.random.default_rng(0)
    seqs = [true.sample(200, rng)[0] for _ in range(5)]
    seqs[2][::7, 1] = np.nan                            # aussi avec valeurs manquantes
    _, fits = baum_welch(seqs, K=3, seed=1, n_init=4, max_iter=60, tol=0.0)
    for m in fits:
        h = np.array(m.loglik_history)
        assert len(h) >= 2
        assert np.all(np.diff(h) >= -1e-7 * np.abs(h[1:])), np.diff(h).min()


def test_baum_welch_recovers_synthetic_parameters():
    true = synthetic_model()
    rng = np.random.default_rng(42)
    seqs = [true.sample(1500, rng)[0] for _ in range(4)]
    best, _ = baum_welch(seqs, K=3, seed=0, n_init=5, max_iter=300, tol=1e-8)
    perm = [int(np.argmin(np.linalg.norm(best.means - mu, axis=1))) for mu in true.means]
    assert sorted(perm) == [0, 1, 2]
    np.testing.assert_allclose(best.means[perm], true.means, atol=0.1)
    np.testing.assert_allclose(best.variances[perm], true.variances, rtol=0.2)
    np.testing.assert_allclose(best.A[np.ix_(perm, perm)], true.A, atol=0.04)
    # vraisemblance au moins aussi bonne que celle des vrais paramètres (à 1 % près)
    assert best.score(seqs) >= true.score(seqs) - 1e-2 * abs(true.score(seqs))


def test_one_em_step_vs_brute_expected_counts():
    """Une itération de Baum-Welch = formules du pas M appliquées aux
    espérances calculées par énumération brute (deux séquences indépendantes)."""
    from loupgris.hmm import _em_step
    pi, A, means, variances, X1 = small_case(T=4, seed=1)
    X2 = small_case(T=3, seed=2)[4]
    K = 3
    pi_n, A_n = np.zeros(K), np.zeros((K, K))
    w, s1, s2 = np.zeros(K), np.zeros((K, 2)), np.zeros((K, 2))
    for X in (X1, X2):
        joint = brute_joint(pi, A, means, variances, X)
        tot = sum(joint.values())
        for path, v in joint.items():
            p = v / tot
            pi_n[path[0]] += p
            for t in range(len(X)):
                w[path[t]] += p
                s1[path[t]] += p * X[t]
                s2[path[t]] += p * X[t] ** 2
            for t in range(len(X) - 1):
                A_n[path[t], path[t + 1]] += p
    mu = s1 / w[:, None]
    exp = GaussianHMM(pi=pi_n / 2, A=A_n / A_n.sum(1, keepdims=True), means=mu,
                      variances=s2 / w[:, None] - mu ** 2)
    m = GaussianHMM(pi=pi.copy(), A=A.copy(), means=means.copy(), variances=variances.copy())
    _em_step(m, [X1, X2], min_var=1e-12)
    for name in ("pi", "A", "means", "variances"):
        np.testing.assert_allclose(getattr(m, name), getattr(exp, name), atol=1e-10, err_msg=name)


def test_batched_forward_backward_equals_per_sequence():
    """La version vectorisée (séquences de longueurs différentes complétées par
    des NaN) redonne exactement loglik et gamma de chaque séquence seule."""
    from loupgris.hmm import Packed, posteriors_batch
    pi, A, means, variances, _ = small_case()
    rng = np.random.default_rng(8)
    seqs = [rng.normal(0, 2, size=(L, 2)) for L in (1, 2, 7, 4, 13)]
    seqs[2][3] = np.nan
    seqs[3][0, 1] = np.nan
    m = GaussianHMM(pi=pi, A=A, means=means, variances=variances)
    np.testing.assert_allclose(m.score_each(seqs), [loglik(pi, A, log_emission(X, means, variances)) for X in seqs],
                               rtol=1e-12)
    # un seul groupe complété (longueurs 1 à 13) : test direct du remplissage
    T = 13
    Xp = np.full((len(seqs), T, 2), np.nan)
    for i, X in enumerate(seqs):
        Xp[i, : len(X)] = X
    mask = np.arange(T)[None, :] < np.array([len(X) for X in seqs])[:, None]
    logB = log_emission(Xp.reshape(-1, 2), means, variances).reshape(len(seqs), T, 3)
    gamma, xi_sum, ll = posteriors_batch(pi, A, logB, mask)
    xi_ref = np.zeros((3, 3))
    for i, X in enumerate(seqs):
        g, xs, lli = posteriors(pi, A, log_emission(X, means, variances))
        np.testing.assert_allclose(gamma[i, : len(X)], g, atol=1e-12)
        assert ll[i] == pytest.approx(lli, rel=1e-12)
        xi_ref += xs
    np.testing.assert_allclose(xi_sum, xi_ref, atol=1e-12)
    assert sum(len(g[0]) for g in Packed(seqs).groups) == len(seqs)


def test_sequences_are_independent_not_chained():
    """La log-vraisemblance de deux séquences = somme des deux (pas de transition entre elles)."""
    true = synthetic_model()
    rng = np.random.default_rng(5)
    X1, X2 = true.sample(30, rng)[0], true.sample(40, rng)[0]
    s = true.score([X1, X2])
    assert s == pytest.approx(true.score([X1]) + true.score([X2]), rel=1e-12)
    assert s != pytest.approx(true.score([np.vstack([X1, X2])]), rel=1e-9)


def test_baum_welch_seeds_reproducible():
    true = synthetic_model()
    seqs = [true.sample(150, np.random.default_rng(9))[0]]
    a, _ = baum_welch(seqs, K=2, seed=3, n_init=2, max_iter=20)
    b, _ = baum_welch(seqs, K=2, seed=3, n_init=2, max_iter=20)
    np.testing.assert_array_equal(a.means, b.means)
    np.testing.assert_array_equal(a.A, b.A)


def test_n_params_and_bic_by_hand():
    m = GaussianHMM(pi=np.ones(2) / 2, A=np.eye(2), means=np.zeros((2, 3)), variances=np.ones((2, 3)))
    # (K-1) + K(K-1) + 2 K d = 1 + 2 + 12 = 15
    assert m.n_params() == 15
    assert bic(-100.0, 15, 50) == pytest.approx(200.0 + 15 * np.log(50))


# ======================================================================
# Flou de Mamdani
# ======================================================================
# Spécification (docstring de loupgris/fuzzy.py), réécrite ici sous une autre
# forme : pour chaque énergie, une grille stress (lignes bas/moyen/haut) x
# distance (colonnes bas/moyen/haut) de « a/taux ».
SPEC = {
    "haut": [["fort/faible", "fort/faible", "max/nul"],
             ["max/moyen", "fort/faible", "max/faible"],
             ["max/fort", "max/moyen", "fort/moyen"]],
    "moyen": [["moyen/faible", "moyen/faible", "faible/faible"],
              ["fort/moyen", "moyen/faible", "moyen/moyen"],
              ["fort/fort", "fort/moyen", "moyen/moyen"]],
    "bas": [["nul/nul", "nul/faible", "faible/faible"],
            ["faible/faible", "faible/faible", "faible/moyen"],
            ["moyen/moyen", "faible/moyen", "faible/moyen"]],
}
PEAK = {"bas": 0.0, "moyen": 0.5, "haut": 1.0}
A_CENTER = {"nul": 0.0, "faible": 0.5, "moyen": 1.0, "fort": 1.5, "max": 2.0}
R_CENTER = {"nul": 0.0, "faible": 0.1, "moyen": 0.3, "fort": 0.6}
# Triangles (pied gauche, sommet, pied droit) des termes du taux (spécification).
# Centroïde d'un triangle plein = (g + c + d) / 3 : 0 ; 0,1333 ; 0,3333 ; 0,6.
R_TRIANGLE = {"nul": (-0.1, 0.0, 0.1), "faible": (0.0, 0.1, 0.3), "moyen": (0.1, 0.3, 0.6), "fort": (0.3, 0.6, 0.9)}
LEVELS = ("bas", "moyen", "haut")


def test_rules_cover_all_27_combinations_exactly_once():
    ante = [r[:3] for r in fuzzy.RULES]
    assert len(fuzzy.RULES) == 27
    assert len(set(ante)) == 27
    assert set(ante) == set(itertools.product(LEVELS, repeat=3))


@pytest.mark.parametrize("e,s,d", list(itertools.product(LEVELS, repeat=3)))
def test_each_rule_alone_at_its_peak_gives_its_consequent(e, s, d):
    """Aux centres des termes, une seule règle a un degré > 0 (degré 1) ; la
    sortie vaut alors le centroïde du triangle conséquent plein, (g + c + d) / 3 :
    le centre pour les termes symétriques (tous ceux de a, et les extrêmes du
    taux grâce à l'univers étendu : 0, 2, 0 et 0,6 exactement)."""
    a_term, r_term = SPEC[e][LEVELS.index(s)][LEVELS.index(d)].split("/")
    a, r, w = fuzzy.infer(PEAK[e], PEAK[s], PEAK[d])
    assert np.count_nonzero(w) == 1 and w.max() == 1.0
    assert a == pytest.approx(A_CENTER[a_term], abs=1e-9)
    assert r == pytest.approx(sum(R_TRIANGLE[r_term]) / 3.0, abs=1e-9)


def test_extremes_are_reached():
    assert fuzzy.infer(1.0, 0.0, 1.0)[:2] == pytest.approx((2.0, 0.0), abs=1e-12)   # début : a = 2
    assert fuzzy.infer(0.0, 0.0, 0.0)[:2] == pytest.approx((0.0, 0.0), abs=1e-12)   # fin : a = 0


def test_input_memberships_by_hand():
    np.testing.assert_allclose(fuzzy.mu_in(0.0), [1, 0, 0])
    np.testing.assert_allclose(fuzzy.mu_in(0.25), [0.5, 0.5, 0])
    np.testing.assert_allclose(fuzzy.mu_in(0.5), [0, 1, 0])
    np.testing.assert_allclose(fuzzy.mu_in(0.9), [0, 0.2, 0.8])
    np.testing.assert_allclose(fuzzy.mu_in(1.7), [0, 0, 1])          # écrêtage
    for x in np.linspace(0, 1, 23):
        assert fuzzy.mu_in(x).sum() == pytest.approx(1.0)


def test_centroid_by_hand_two_rules():
    """energy = 0,75 (moyen 0,5 ; haut 0,5), stress = 0, distance = 1.
    Règles actives, degré 0,5 : R12 (moyen, bas, haut) -> a faible, taux faible ;
    R03 (haut, bas, haut) -> a max, taux nul.

    a : trapèzes disjoints de même aire, centrés en 0,5 et 2 -> centroïde 1,25.
    taux : agrégat = montée de -0,1 à -0,05 (triangle, aire 0,0125, centre
    -0,0667), plateau 0,5 de -0,05 à 0,2 (aire 0,125, centre 0,075), descente
    de 0,2 à 0,3 (aire 0,025, centre 0,2333) -> moment 0,014375 / aire 0,1625
    = 0,0884615."""
    a, r, w = fuzzy.infer(0.75, 0.0, 1.0)
    active = {fuzzy.RULE_NAMES[i]: w[i] for i in np.flatnonzero(w)}
    assert active == pytest.approx({"R03": 0.5, "R12": 0.5})
    assert a == pytest.approx(1.25, abs=1e-9)
    assert r == pytest.approx(0.014375 / 0.1625, abs=1e-6)


def test_centroid_single_clipped_asymmetric_triangle_by_hand():
    """Triangle (0 ; 0,1 ; 0,3) écrêté à 0,5 : triangle (aire 0,0125, centre
    0,0333) + rectangle 0,05-0,2 (aire 0,075, centre 0,125) + triangle 0,2-0,3
    (aire 0,025, centre 0,2333) -> 0,015625 / 0,1125 = 0,138889."""
    mf = np.minimum(0.5, fuzzy.tri(fuzzy.RATE_GRID, 0.0, 0.1, 0.3))
    assert fuzzy.centroid(fuzzy.RATE_GRID, mf) == pytest.approx(0.015625 / 0.1125, abs=1e-6)


def test_outputs_in_bounds_and_clip_is_only_a_safety_net():
    rng = np.random.default_rng(0)
    pts = np.vstack([rng.random((3000, 3)), rng.uniform(-1, 2, (500, 3)),
                     np.array(list(itertools.product([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1], repeat=3)))])
    for e, s, d in pts:
        w = fuzzy.firing_strengths(e, s, d)
        a_raw = fuzzy._defuzz(w, fuzzy._RULE_A, fuzzy._A_MF, fuzzy.A_GRID)
        r_raw = fuzzy._defuzz(w, fuzzy._RULE_R, fuzzy._R_MF, fuzzy.RATE_GRID)
        assert -1e-12 <= a_raw <= 2 + 1e-12 and -1e-12 <= r_raw <= 0.6 + 1e-12
        a, r, _ = fuzzy.infer(e, s, d)
        assert 0.0 <= a <= 2.0 and 0.0 <= r <= 1.0


def test_design_principles_at_rule_level():
    """P1 : a non croissant quand l'énergie baisse ; P2 : taux non décroissant avec le stress."""
    ia = {n: i for i, n in enumerate(A_CENTER)}
    ir = {n: i for i, n in enumerate(R_CENTER)}
    table = {r[:3]: (r[3], r[4]) for r in fuzzy.RULES}
    for s, d in itertools.product(LEVELS, repeat=2):
        a_seq = [ia[table[(e, s, d)][0]] for e in ("haut", "moyen", "bas")]
        assert a_seq == sorted(a_seq, reverse=True), (s, d, a_seq)
    for e, d in itertools.product(LEVELS, repeat=2):
        r_seq = [ir[table[(e, s, d)][1]] for s in LEVELS]
        assert r_seq == sorted(r_seq), (e, d, r_seq)


# ======================================================================
# Contrôleurs
# ======================================================================
@pytest.mark.parametrize("cls", [FuzzyController, HMMFuzzyController])
def test_controller_outputs_in_bounds_random_inputs(cls):
    c = cls()
    c.reset()
    rng = np.random.default_rng(1)
    for e, s, d in rng.uniform(-0.5, 1.5, size=(2000, 3)):
        a, r = c.step(e, s, d)
        assert 0.0 <= a <= 2.0 and 0.0 <= r <= 1.0
    act = c.activation()
    assert act["frac_dominant"].sum() == pytest.approx(1.0)
    assert c.n_steps == 2000


@pytest.mark.parametrize("cls", [FuzzyController, HMMFuzzyController])
def test_controller_plugged_in_multipack_contract(cls):
    f = make_benchmark("rastrigin", 5, shifted=True, seed=1001)
    c = cls()
    log: list = []
    res = multipack_optimize(f, 5, f.lb, f.ub, 1234, 1001, controller=c, log=log)
    assert res.n_evals == 1234 and len(res.history) == 1234
    assert np.all(np.diff(res.history) <= 0)
    a = np.array([r["a"] for r in log])
    rate = np.array([r["rate"] for r in log])
    assert np.all((a >= 0) & (a <= 2)) and np.all((rate >= 0) & (rate <= 1))
    assert c.n_steps == len(log)                       # un step par itération
    # reset() rend le contrôleur réutilisable : même run, même résultat
    res2 = multipack_optimize(f, 5, f.lb, f.ub, 1234, 1001, controller=c)
    assert res2.best_f == res.best_f
    np.testing.assert_array_equal(res2.history, res.history)


def test_hmm_controller_is_causal_and_uses_filtered_belief():
    """Les sorties jusqu'à t ne dépendent pas des entrées après t, et la
    croyance est le filtre batch P(z_t | o_1..t) du HMM a priori."""
    rng = np.random.default_rng(3)
    seq = rng.random((60, 3))
    c1, c2 = HMMFuzzyController(), HMMFuzzyController()
    out1, beliefs = [], []
    for e, s, d in seq:
        out1.append(c1.step(e, s, d))
        beliefs.append(c1.belief)
    seq2 = seq.copy()
    seq2[30:] = rng.random((30, 3))
    out2 = [c2.step(e, s, d) for e, s, d in seq2]
    assert out1[:30] == out2[:30]
    assert out1[30:] != out2[30:]
    batch = filter_probs(CTRL_PI, CTRL_A, log_emission(seq[:, 1:], CTRL_MEANS, CTRL_VARIANCES))
    np.testing.assert_allclose(np.array(beliefs), batch, atol=1e-12)


def test_hmm_controller_smoothed_inputs_by_hand():
    """Premier pas : croyance = pi * b(o) normalisé ; le flou reçoit
    l'espérance (stress, distance) sous cette croyance. Recalcul indépendant."""
    o = np.array([0.3, 0.6])
    b = np.array([CTRL_PI[k] * norm.pdf(o[0], CTRL_MEANS[k, 0], 0.25) * norm.pdf(o[1], CTRL_MEANS[k, 1], 0.25)
                  for k in range(4)])
    b /= b.sum()
    s_t, d_t = b @ CTRL_MEANS
    c = HMMFuzzyController()
    assert c.step(0.4, o[0], o[1]) == pytest.approx(fuzzy.infer(0.4, s_t, d_t)[:2], abs=1e-12)


def test_controller_hmm_states_are_the_shared_contract():
    assert len(STATES) == 4 == CTRL_A.shape[0]
    np.testing.assert_allclose(CTRL_A.sum(axis=1), 1.0)
    assert CTRL_PI.sum() == pytest.approx(1.0)
    assert not np.allclose(CTRL_A, CTRL_A.T)          # transposition détectable


# ======================================================================
# Non-enchaînement dans Baum-Welch
# ======================================================================
def test_baum_welch_one_iteration_equals_em_step_on_separate_sequences():
    """baum_welch(init=m, max_iter=1) = une itération EM sur les séquences
    SÉPARÉES (longueurs différentes) ; et la log-vraisemblance initiale est la
    somme des log-vraisemblances des séquences prises une à une. Enchaîner les
    séquences dans Baum-Welch change les deux."""
    from loupgris.hmm import _em_step
    true = synthetic_model()
    rng = np.random.default_rng(12)
    seqs = [true.sample(L, rng)[0] for L in (3, 17, 1, 40, 8)]
    m0 = GaussianHMM(pi=np.array([0.2, 0.5, 0.3]),
                     A=np.array([[0.5, 0.3, 0.2], [0.1, 0.6, 0.3], [0.3, 0.3, 0.4]]),
                     means=np.array([[-2.0, 0.5], [0.5, 1.0], [2.0, -0.5]]),
                     variances=np.ones((3, 2)))
    best, _ = baum_welch(seqs, K=3, init=m0, max_iter=1, min_var=1e-3)
    ref = GaussianHMM(pi=m0.pi.copy(), A=m0.A.copy(), means=m0.means.copy(), variances=m0.variances.copy())
    ll0 = _em_step(ref, seqs, min_var=1e-3)
    assert ll0 == pytest.approx(sum(loglik(m0.pi, m0.A, log_emission(X, m0.means, m0.variances)) for X in seqs),
                                rel=1e-12)
    assert best.loglik_history[0] == pytest.approx(ll0, rel=1e-12)
    for name in ("pi", "A", "means", "variances"):
        np.testing.assert_allclose(getattr(best, name), getattr(ref, name), atol=1e-12, err_msg=name)


# ======================================================================
# Pipeline du HMM réel (experiments/run_control.py), sur données SYNTHÉTIQUES
# ======================================================================
def _run_control():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "experiments" / "run_control.py"
    spec = importlib.util.spec_from_file_location("run_control_sous_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def synthetic_steps(seed=0):
    """Pas SYNTHÉTIQUES au format de make_steps (colonnes utiles seulement) :
    2 loups, pas de 2 h ; segments de longueurs variées séparés par des trous,
    dont un segment de 200 pas (400 h) qui traverse les coupures."""
    rng = np.random.default_rng(seed)
    rows, seg = [], 0
    t0 = pd.Timestamp("2006-03-01", tz="UTC")
    for wolf in ("A", "B"):
        t = t0 + pd.Timedelta(hours=7 * (wolf == "B"))
        for L in (5, 12, 1, 200, 30, 3, 60, 8, 25):
            for k in range(L):
                rows.append({"wolf_id": wolf, "segment_id": seg, "step_idx": k, "t_start": t,
                             "t_end": t + pd.Timedelta(hours=2), "y1": rng.normal(5, 2),
                             "y2": np.nan if k == 0 or rng.random() < 0.3 else rng.uniform(-1, 1)})
                t += pd.Timedelta(hours=2)
            seg += 1
            t += pd.Timedelta(hours=int(rng.integers(5, 40)))       # coupure
    return pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)





def test_sequences_one_per_segment_never_chained():
    rc = _run_control()
    st = synthetic_steps()
    seqs = rc.sequences(st)
    assert len(seqs) == st.segment_id.nunique()
    by_seg = {s: g.sort_values("step_idx")[["y1", "y2"]].to_numpy() for s, g in st.groupby("segment_id")}
    for X, s in zip(seqs, sorted(by_seg)):
        np.testing.assert_array_equal(X, by_seg[s])


@pytest.mark.parametrize("q_cut,q_end", [(0.6, 0.8), (0.8, None), (0.5, None)])
def test_temporal_split_purged_and_after_cut(q_cut, q_end):
    rc = _run_control()
    assert rc.PURGE_H == 72.0                         # spécification (NOTES) : 72 h
    st = synthetic_steps(1)
    tr, te, cut = rc.temporal_split(st, q_cut, q_end)
    assert len(tr) > 0 and len(te) > 0
    h72 = pd.Timedelta(hours=72)
    assert cut == st.t_start.quantile(q_cut)
    assert tr.t_end.max() <= cut - h72               # entraînement fini 72 h avant la coupure
    assert te.t_start.min() >= cut + h72             # test commence 72 h après la coupure
    assert te.t_start.min() - tr.t_end.max() >= 2 * h72
    if q_end is not None:
        assert te.t_end.max() <= st.t_start.quantile(q_end)
    assert not set(tr.segment_id) & set(te.segment_id)   # aucun segment commun
    # complétude : tout pas éligible (hors segments d'entraînement) est bien en test
    elig = st[(st.t_start >= cut + h72) & ((st.t_end <= st.t_start.quantile(q_end)) if q_end else True)]
    elig = elig[~elig.segment_id.isin(tr.segment_id)]
    assert len(te) == len(elig)


def test_standardization_learned_on_train_only():
    rc = _run_control()
    rng = np.random.default_rng(4)
    train = [np.column_stack([rng.normal(3, 2, L), rng.uniform(-1, 1, L)]) for L in (5, 9, 2, 14)]
    train[1][2, 1] = np.nan
    test = [np.column_stack([rng.normal(3, 2, L), rng.uniform(-1, 1, L)]) for L in (4, 7)]
    task = {"dop": "x", "K": 2, "n_init": 2, "max_iter": 5, "split": "s", "fold": "f"}
    r1 = rc.fit_task({**task, "train": train, "test": test})
    r2 = rc.fit_task({**task, "train": train, "test": [10.0 * X + 50.0 for X in test]})
    allx = np.concatenate(train)
    np.testing.assert_allclose(r1["mu"], np.nanmean(allx, axis=0), rtol=1e-12)
    np.testing.assert_allclose(r1["sd"], np.nanstd(allx, axis=0), rtol=1e-12)
    np.testing.assert_array_equal(r1["mu"], r2["mu"])
    np.testing.assert_array_equal(r1["sd"], r2["sd"])
    assert r1["ll_train"] == r2["ll_train"]
    assert not np.allclose(r1["ll_test_each"], r2["ll_test_each"])


def test_raw_loglik_jacobian_by_hand():
    """Modèle à 1 état sur l'échelle normalisée z = (x - mu) / sd ; sur
    l'échelle d'origine, x_j ~ N(mu_j + sd_j m_j, sd_j^2 v_j). La
    log-vraisemblance d'origine (scipy, à la main) = celle de z - sum log sd_j
    sur les coordonnées observées."""
    rc = _run_control()
    mu, sd = np.array([4.0, 0.1]), np.array([2.5, 0.4])
    m = GaussianHMM(pi=np.array([1.0]), A=np.array([[1.0]]), means=np.array([[0.3, -0.2]]),
                    variances=np.array([[0.8, 1.5]]))
    X = np.array([[5.0, 0.3], [2.0, np.nan], [7.5, -0.6]])
    expected = sum(norm.logpdf(X[t, j], mu[j] + sd[j] * m.means[0, j], sd[j] * np.sqrt(m.variances[0, j]))
                   for t in range(3) for j in range(2) if not np.isnan(X[t, j]))
    got = rc.raw_loglik(m, [X], mu, sd)
    assert got.shape == (1,)
    assert got[0] == pytest.approx(expected, rel=1e-12)
    ll_z = m.score([(X - mu) / sd])
    assert got[0] == pytest.approx(ll_z - (3 * np.log(sd[0]) + 2 * np.log(sd[1])), rel=1e-12)
