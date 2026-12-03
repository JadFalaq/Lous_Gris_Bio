"""Phase 2 : EDP du marquage olfactif, ∂c/∂t = D Δc − λ c + s (2D, Neumann).

Usage :
    .venv/bin/python experiments/run_pde.py --quick   # grilles réduites, results/pde/quick/
    .venv/bin/python experiments/run_pde.py           # protocole complet, results/pde/

Contenu :
1. solution analytique en cosinus (plusieurs modes) : erreurs ;
2. ordre de convergence en espace (Δt fixe très petit), en temps (grille fixe,
   référence semi-discrète exacte) et combiné : Δt = 0,5 × limite (prévu), puis
   Δt = 0,25 × limite, cas AJOUTÉ APRÈS COUP, une fois constatée une compensation
   partielle des erreurs d'espace et de temps à 0,5 × limite ;
3. instabilité au-delà de Δt_max = 1/(4D/h² + λ) (0,95 à 1,10 × la limite) ;
4. illustration SYNTHÉTIQUE d'un territoire marqué (bilan de masse, positivité).

Le modèle est une illustration SYNTHÉTIQUE : aucun paramètre n'est estimé
sur de vrais loups.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from loupgris import pde as P  # noqa: E402

TAG = "SYNTHÉTIQUE"
MARK_BEGIN = "<!-- DEBUT RESULTATS AUTO (généré par experiments/run_pde.py) -->"
MARK_END = "<!-- FIN RESULTATS AUTO -->"


def fr(x: float, nd: int = 3, sci: bool = False) -> str:
    s = f"{x:.{nd}e}" if sci else f"{x:.{nd}f}"
    return s.replace(".", ",")


def errors(c, X, Y, n, dt, D, lam, h, k, m):
    """Erreur totale (vs continu), temporelle (vs semi-discret) et spatiale
    (semi-discret vs continu), en norme max et L2 discrète."""
    t = n * dt
    cont = P.analytic_cosine(X, Y, t, D, lam, k, m)
    semi = P.semidiscrete_cosine(X, Y, t, D, lam, h, k, m)
    full = P.fully_discrete_cosine(X, Y, n, dt, D, lam, h, k, m)
    L = X.shape[0] * h

    def l2(v):
        return float(np.sqrt(h**2 * np.sum(v**2) / L**2))

    return {"t": t, "err_max": float(np.abs(c - cont).max()), "err_l2": l2(c - cont),
            "err_temps_max": float(np.abs(c - semi).max()),
            "err_espace_max": float(np.abs(semi - cont).max()),
            "ecart_schema_exact_max": float(np.abs(c - full).max()),
            "amplitude_exacte": float(np.abs(cont).max())}


def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


# ---------------------------------------------------------------------------

def exp_analytic(cfg):
    D, lam, N, T = 1.0, 2.0, cfg["N_analytic"], 0.02
    X, Y, h = P.grid(N)
    lim = P.dt_limit(D, h, lam)
    n = math.ceil(T / (0.5 * lim))
    dt = T / n
    rows = []
    for k, m in [(1, 0), (1, 2), (2, 2), (3, 1), (0, 4)]:
        c = P.solve(P.cosine_mode(X, Y, k, m), D, lam, 0.0, h, dt, n)
        e = errors(c, X, Y, n, dt, D, lam, h, k, m)
        rows.append({"donnees": TAG, "k": k, "m": m, "N": N, "D": D, "lambda": lam, "dt": dt,
                     "dt_sur_limite": dt / lim, "n_pas": n, **e,
                     "err_max_relative": e["err_max"] / e["amplitude_exacte"]})
    return pd.DataFrame(rows)


def exp_space(cfg):
    D, lam, k, m, T = 1.0, 1.0, 1, 2, 0.02
    Ns = cfg["N_space"]
    dt = T / math.ceil(T / (0.1 * P.dt_limit(D, 1.0 / max(Ns), lam)))
    n = round(T / dt)
    rows = []
    for N in Ns:
        X, Y, h = P.grid(N)
        c = P.solve(P.cosine_mode(X, Y, k, m), D, lam, 0.0, h, dt, n)
        rows.append({"donnees": TAG, "etude": "espace", "N": N, "h": h, "dt": dt, "n_pas": n,
                     **errors(c, X, Y, n, dt, D, lam, h, k, m)})
    return pd.DataFrame(rows)


def exp_time(cfg):
    D, lam, k, m, N = 1.0, 2.0, 2, 3, cfg["N_time"]
    X, Y, h = P.grid(N)
    lim = P.dt_limit(D, h, lam)
    n0 = 32
    rows = []
    for j in range(cfg["n_time"]):
        dt = lim / 2**j
        n = n0 * 2**j
        c = P.solve(P.cosine_mode(X, Y, k, m), D, lam, 0.0, h, dt, n)
        rows.append({"donnees": TAG, "etude": "temps", "N": N, "h": h, "dt": dt,
                     "dt_sur_limite": dt / lim, "n_pas": n, **errors(c, X, Y, n, dt, D, lam, h, k, m)})
    return pd.DataFrame(rows)


def exp_combined(cfg, factor):
    D, lam, k, m, T = 1.0, 1.0, 1, 2, 0.02
    rows = []
    for N in cfg["N_space"]:
        X, Y, h = P.grid(N)
        n = math.ceil(T / (factor * P.dt_limit(D, h, lam)))
        dt = T / n
        c = P.solve(P.cosine_mode(X, Y, k, m), D, lam, 0.0, h, dt, n)
        rows.append({"donnees": TAG, "etude": f"combine_{factor}", "N": N, "h": h, "dt": dt,
                     "n_pas": n, "r_D_dt_sur_h2": D * dt / h**2,
                     **errors(c, X, Y, n, dt, D, lam, h, k, m)})
    return pd.DataFrame(rows)


def orders(df, xcol, ycol):
    x, y = df[xcol].to_numpy(), df[ycol].to_numpy()
    loc = np.log(y[:-1] / y[1:]) / np.log(x[:-1] / x[1:])
    return slope(x, y), loc


def exp_instability(cfg):
    N, D, lam, n = cfg["N_instab"], 1.0, 0.1, cfg["n_instab"]
    _, _, h = P.grid(N)
    lim = P.dt_limit(D, h, lam)
    lim_vn = P.stability_limit_exact(D, h, lam, N)
    c0 = np.zeros((N, N))
    c0[N // 2, N // 2] = 1.0 / h**2  # dépôt ponctuel de masse 1
    rows, series, finals = [], {}, {}
    for f in [0.95, 1.0, 1.02, 1.05, 1.10]:
        dt = f * lim
        c, hist = P.solve(c0, D, lam, 0.0, h, dt, n, monitor=True, allow_unstable=f > 1)
        g_pred = abs(1.0 - dt * (lam + 8 * D / h**2 * math.cos(math.pi / (2 * N)) ** 2))
        tail = hist["maxabs"][n // 2:]
        g_obs = float(np.exp(np.polyfit(np.arange(tail.size), np.log(tail), 1)[0]))
        first_neg = np.flatnonzero(hist["min"] < 0)
        rows.append({"donnees": TAG, "facteur_dt": f, "dt": dt, "dt_limite": lim,
                     "dt_seuil_von_neumann": lim_vn, "N": N, "D": D, "lambda": lam, "n_pas": n,
                     "max_abs_initial": hist["maxabs"][0], "max_abs_final": hist["maxabs"][-1],
                     "min_final": hist["min"][-1], "min_global": hist["min"].min(),
                     "premier_pas_negatif": int(first_neg[0]) if first_neg.size else -1,
                     "masse_initiale": hist["mass"][0], "masse_finale": hist["mass"][-1],
                     "masse_finale_attendue": (1 - lam * dt) ** n,
                     "facteur_amplification_mode_max_predit": g_pred,
                     "facteur_croissance_observe_2e_moitie": g_obs})
        series[f] = hist
        finals[f] = c
    return pd.DataFrame(rows), series, finals, lim, lim_vn


def exp_territory(cfg):
    """Illustration SYNTHÉTIQUE : marques déposées le long d'une frontière
    circulaire et au site de tanière, évaporation λ, flux nul aux bords."""
    N, L, D, lam = cfg["N_terr"], 1.0, 2e-3, 0.5
    X, Y, h = P.grid(N, L)
    r = np.hypot(X - 0.5, Y - 0.5)
    s = 2.0 * np.exp(-((r - 0.35) / 0.02) ** 2) * (np.cos(8 * np.arctan2(Y - 0.5, X - 0.5)) > 0.3)
    s += 5.0 * np.exp(-(((X - 0.45) ** 2 + (Y - 0.55) ** 2) / 0.03**2))
    dt = 0.9 * P.dt_limit(D, h, lam)
    T = 10.0  # ≈ 5 / λ : proche du régime stationnaire
    n = math.ceil(T / dt)
    c, hist = P.solve(np.zeros((N, N)), D, lam, s, h, dt, n, monitor=True)
    M = hist["mass"]
    pred = (1 - lam * dt) * M[:-1] + dt * h**2 * s.sum()
    bal = float(np.abs(M[1:] - pred).max() / max(M.max(), 1e-300))
    steady_mass = h**2 * s.sum() / lam
    info = {"donnees": TAG, "N": N, "D": D, "lambda": lam, "dt": dt, "n_pas": n, "T": n * dt,
            "min_global": float(hist["min"].min()), "ecart_relatif_max_bilan_masse": bal,
            "masse_finale": float(M[-1]), "masse_stationnaire_theorique": steady_mass,
            "longueur_diffusion_sqrt_D_sur_lambda": math.sqrt(D / lam)}
    return pd.DataFrame([info]), (X, Y, s, c, hist)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_convergence(sp, tm, cb, cb2, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    ax.loglog(sp.h, sp.err_max, "o-", label="erreur totale (max)")
    ax.loglog(sp.h, sp.err_espace_max, "s--", label="part spatiale")
    ax.loglog(sp.h, sp.err_temps_max, "^:", label="part temporelle")
    ref = sp.err_max.iloc[0] * (sp.h / sp.h.iloc[0]) ** 2
    ax.loglog(sp.h, ref, "k-", alpha=0.4, label="pente 2")
    ax.set_xlabel("h")
    ax.set_title(f"espace (Δt fixe), pente {slope(sp.h, sp.err_max):.2f}")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.loglog(tm.dt, tm.err_temps_max, "o-", label="vs solution semi-discrète")
    ref = tm.err_temps_max.iloc[0] * (tm.dt / tm.dt.iloc[0])
    ax.loglog(tm.dt, ref, "k-", alpha=0.4, label="pente 1")
    ax.set_xlabel("Δt")
    ax.set_title(f"temps (N = {int(tm.N.iloc[0])}), pente {slope(tm.dt, tm.err_temps_max):.2f}")
    ax.legend(fontsize=8)
    ax = axes[2]
    for df, mk, lab in [(cb, "o-", "Δt = 0,5 × limite"), (cb2, "s-", "Δt = 0,25 × limite")]:
        ax.loglog(df.h, df.err_max, mk, label=f"{lab}, pente {slope(df.h, df.err_max):.2f}")
    ax.loglog(cb.h, cb.err_espace_max, "k:", alpha=0.6, label="part spatiale seule")
    ref = cb2.err_max.iloc[0] * (cb2.h / cb2.h.iloc[0]) ** 2
    ax.loglog(cb2.h, ref, "k-", alpha=0.4, label="pente 2")
    ax.set_xlabel("h")
    ax.set_title("combiné (Δt ∝ h²)")
    ax.legend(fontsize=7)
    for a in axes:
        a.grid(alpha=0.3, which="both")
        a.set_ylabel("erreur max")
    fig.suptitle("Vérification numérique (aucune donnée) – convergence vers la solution en cosinus (Neumann), Euler explicite")
    fig.tight_layout()
    fig.savefig(out / "convergence.png", dpi=130)
    plt.close(fig)


def fig_instability(inst, series, finals, lim, lim_vn, out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0))
    for f, hist in series.items():
        axes[0].semilogy(hist["maxabs"], label=f"Δt = {f:.2f} × limite")
        mn = hist["min"]
        axes[1].plot(np.arange(mn.size), np.sign(mn) * np.log10(1 + np.abs(mn)), label=f"{f:.2f}")
    axes[0].set_xlabel("pas")
    axes[0].set_ylabel("max |c|")
    axes[0].set_title("croissance de max |c|")
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("pas")
    axes[1].set_ylabel("signe(min c) · log10(1 + |min c|)")
    axes[1].set_title("minimum du champ (positivité)")
    axes[1].legend(fontsize=8, title="facteur")
    c = finals[1.05]
    N = c.shape[0]
    zoom = c[N // 2 - 8:N // 2 + 8, N // 2 - 8:N // 2 + 8]
    v = np.abs(zoom).max()
    im = axes[2].imshow(zoom.T / v, origin="lower", cmap="RdBu_r", vmin=-1, vmax=1)
    axes[2].set_title("Δt = 1,05 × limite : champ final (zoom 16×16)\nmotif en damier = mode le plus raide", fontsize=10)
    fig.colorbar(im, ax=axes[2], label=f"c / max |c|  (max |c| = {v:.1e})")
    for a in axes[:2]:
        a.grid(alpha=0.3)
    fig.suptitle(f"Vérification numérique (aucune donnée) – instabilité au-delà de Δt_max = 1/(4D/h² + λ) = {lim:.3e}\n"
                 f"(seuil de von Neumann exact = {lim_vn / lim:.5f} × limite)")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "instabilite.png", dpi=130)
    plt.close(fig)


def fig_territory(data, out):
    X, Y, s, c, hist = data
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    im = axes[0].imshow(s.T, origin="lower", extent=[0, 1, 0, 1], cmap="viridis")
    axes[0].set_title("dépôt s(x, y)")
    fig.colorbar(im, ax=axes[0])
    im = axes[1].imshow(c.T, origin="lower", extent=[0, 1, 0, 1], cmap="magma")
    axes[1].set_title("concentration c au temps final")
    fig.colorbar(im, ax=axes[1])
    axes[2].plot(hist["mass"])
    axes[2].set_xlabel("pas")
    axes[2].set_ylabel("masse h² Σ c")
    axes[2].set_title("masse (tend vers h² Σ s / λ)")
    axes[2].grid(alpha=0.3)
    fig.suptitle(f"{TAG} – illustration d'un territoire marqué (paramètres arbitraires)")
    fig.tight_layout()
    fig.savefig(out / "territoire_synthetique.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------

def notes(cfg, an, sp, tm, cb, cb2, inst, lim, lim_vn, terr, dur):
    p_sp, loc_sp = orders(sp, "h", "err_max")
    p_spx, _ = orders(sp, "h", "err_espace_max")
    p_tm, loc_tm = orders(tm, "dt", "err_temps_max")
    p_cb, loc_cb = orders(cb, "h", "err_max")
    p_cb2, loc_cb2 = orders(cb2, "h", "err_max")
    p_cbx, _ = orders(cb, "h", "err_espace_max")
    p_cbt, _ = orders(cb, "h", "err_temps_max")
    # Compensation des erreurs d'espace et de temps (mode (1, 2), D = 1, λ = 1 en étude combinée) :
    # au 1er ordre, erreur sur le taux ≈ D(k⁴ + m⁴)π⁴h²/12 (espace, > 0) − Δt μ²/2 (temps), μ = D(k² + m²)π² + λ,
    # nulle pour r = DΔt/h² = r* = D²(k⁴ + m⁴)π⁴ / (6 μ²).
    kk, mm, Dc, lamc = 1, 2, 1.0, 1.0
    mu_c = Dc * (kk**2 + mm**2) * math.pi**2 + lamc
    r_star = Dc**2 * (kk**4 + mm**4) * math.pi**4 / (6 * mu_c**2)
    r_star0 = (kk**4 + mm**4) / (6 * (kk**2 + mm**2) ** 2)
    r_fin = float(cb.r_D_dt_sur_h2.iloc[-1])
    r_8 = float(cb.r_D_dt_sur_h2.iloc[0])
    resid = abs(1 - r_fin / r_star)
    resid_8 = abs(1 - r_8 / r_star)
    rel_g = (inst.facteur_croissance_observe_2e_moitie / inst.facteur_amplification_mode_max_predit - 1).abs()
    rel_g = rel_g[inst.facteur_dt > 1]
    L = [MARK_BEGIN, "", f"## Résultats – mode {'quick' if cfg['quick'] else 'complet'}", ""]
    if cfg["quick"]:
        L += ["**Mode --quick : grilles réduites, vérification que le script tourne.**", ""]
    L += [f"Durées mesurées : " + ", ".join(f"{k} {fr(v, 1)} s" for k, v in dur.items()) + ".", "",
          "### Modèle et schéma",
          "∂c/∂t = D Δc − λ c + s sur [0, L]², flux nul aux bords. Grille à centres de mailles (N × N, h = L/N), "
          "laplacien à 5 points, mailles fantômes miroirs (Neumann), Euler explicite. "
          "Contrainte imposée par le code : Δt ≤ 1/(4D/h² + λ) (sinon `ValueError`, sauf `allow_unstable=True`). "
          "Elle garantit un coefficient central 1 − Δt(4D/h² + λ) ≥ 0, donc la positivité et la stabilité.", "",
          "### 1. Solution analytique en cosinus (`erreurs_analytiques.csv`)",
          "c = cos(kπx/L) cos(mπy/L) exp(−(D(k² + m²)π²/L² + λ)t), s = 0, D = 1, λ = 2, L = 1, t = 0,02, "
          f"N = {int(an.N.iloc[0])}, Δt ≈ 0,5 × limite.", "",
          "| (k, m) | erreur max | erreur max relative | erreur L2 | écart au schéma exact (1 + Δt μ_h)^n |",
          "|---|---|---|---|---|"]
    for _, r in an.iterrows():
        L.append(f"| ({r.k}, {r.m}) | {fr(r.err_max, 2, True)} | {fr(r.err_max_relative, 2, True)} | "
                 f"{fr(r.err_l2, 2, True)} | {fr(r.ecart_schema_exact_max, 1, True)} |")
    L += ["", "La dernière colonne compare la solution numérique à la solution EXACTE du schéma discret "
          "(le mode cosinus est un vecteur propre du laplacien discret de Neumann) : l'écart est au niveau de l'arrondi, "
          "ce qui vérifie le stencil, le bord et le terme λ. La solution analytique est retrouvée (erreur relative ≤ "
          f"{fr(an.err_max_relative.max(), 1, True)}).", "",
          "### 2. Ordres de convergence (`convergence.csv`)", "",
          f"- **Espace** (D = 1, λ = 1, mode (1, 2), t = 0,02, Δt fixe = {fr(sp.dt.iloc[0], 2, True)}, N = "
          f"{', '.join(str(int(v)) for v in sp.N)}) : pente globale **{fr(p_sp, 3)}** (attendue 2) ; "
          f"ordres locaux {', '.join(fr(v, 3) for v in loc_sp)} ; pente de la seule part spatiale {fr(p_spx, 3)}. "
          f"Sur la grille la plus fine, la part temporelle ({fr(float(sp.err_temps_max.iloc[-1]), 1, True)}, constante car Δt est fixe) "
          "n'est plus négligeable devant la part spatiale et de signe opposé : le dernier ordre local est gonflé pour cette raison ; "
          "la pente de la part spatiale seule est la mesure propre.",
          f"- **Temps** (N = {int(tm.N.iloc[0])}, mode (2, 3), λ = 2, Δt = limite / 2^j, j = 0..{len(tm) - 1}, "
          "référence = solution semi-discrète exacte, donc erreur purement temporelle) : pente **"
          f"{fr(p_tm, 3)}** (attendue 1) ; ordres locaux {', '.join(fr(v, 3) for v in loc_tm)}.",
          f"- **Combiné, Δt = 0,5 × limite** (Δt ∝ h² ; r = DΔt/h² = {fr(r_fin, 3)} pour N ≥ 16, mais {fr(r_8, 3)} à N = {int(cb.N.iloc[0])} "
          "car le nombre de pas est arrondi à l'entier supérieur) : pente globale {p} ; ordres locaux {loc}. ".format(
              p=fr(p_cb, 3), loc=', '.join(fr(v, 3) for v in loc_cb))
          + f"Les ordres locaux valent environ 2 dès N = 16 : la pente globale de {fr(p_cb, 3)} vient du seul point N = {int(cb.N.iloc[0])}. "
          f"Explication : la part spatiale (pente {fr(p_cbx, 3)}) et la part temporelle (pente {fr(p_cbt, 3)}) sont chacune d'ordre 2 "
          "en h mais de signes opposés (le laplacien discret sous-estime la décroissance, Euler explicite la surestime). Au premier ordre, "
          "elles s'annulent pour r* = D²(k⁴ + m⁴)π⁴ / [6 (D(k² + m²)π² + λ)²] "
          f"= {fr(r_star, 3)} sur le mode (1, 2) avec λ = 1 ({fr(r_star0, 3)} sans λ). Au r utilisé ({fr(r_fin, 3)}), le terme en h² "
          f"n'est pas annulé mais réduit à environ {fr(100 * resid, 0)} % de la part spatiale seule : l'erreur totale reste d'ordre 2, "
          f"avec une petite constante. À N = {int(cb.N.iloc[0])} seulement, r = {fr(r_8, 3)} est plus proche de r* (résidu ≈ "
          f"{fr(100 * resid_8, 0)} %) : la compensation y est presque complète et les termes d'ordre supérieur dominent, d'où l'ordre local "
          f"de {fr(loc_cb[0], 3)}.",
          f"- **Combiné, Δt = 0,25 × limite** (r ≈ 0,0625, sans compensation ; cas AJOUTÉ après avoir constaté la compensation "
          f"ci-dessus) : pente **{fr(p_cb2, 3)}** (attendue 2) ; ordres locaux {', '.join(fr(v, 3) for v in loc_cb2)}.", "",
          "| étude | N | Δt | erreur max | part spatiale | part temporelle |", "|---|---|---|---|---|---|"]
    for df in (sp, tm, cb, cb2):
        for _, r in df.iterrows():
            L.append(f"| {r.etude} | {int(r.N)} | {fr(r['dt'], 3, True)} | {fr(r.err_max, 3, True)} | "
                     f"{fr(r.err_espace_max, 3, True)} | {fr(r.err_temps_max, 3, True)} |")
    L += ["", "Figure : `convergence.png`.", "",
          "### 3. Instabilité au-delà de la limite (`instabilite.csv`, `instabilite.png`)",
          f"N = {int(inst.N.iloc[0])}, D = 1, λ = 0,1, dépôt ponctuel de masse 1 au centre, {int(inst.n_pas.iloc[0])} pas. "
          f"Δt_max = 1/(4D/h² + λ) = {fr(lim, 4, True)} ; seuil de stabilité de von Neumann exact pour cette grille "
          f"2/(λ + 8D/h² cos²(π/2N)) = {fr(lim_vn / lim, 5)} × Δt_max (un peu au-dessus : la borne imposée est suffisante et "
          "garantit en plus la positivité).", "",
          "| Δt / limite | max abs final | min global | 1er pas avec c < 0 | |g| prédit (mode max) | croissance observée par pas | masse finale / attendue |",
          "|---|---|---|---|---|---|---|"]
    for _, r in inst.iterrows():
        neg = "aucun" if r.premier_pas_negatif < 0 else str(int(r.premier_pas_negatif))
        L.append(f"| {fr(r.facteur_dt, 2)} | {fr(r.max_abs_final, 3, True)} | {fr(r.min_global, 3, True)} | {neg} | "
                 f"{fr(r.facteur_amplification_mode_max_predit, 4)} | {fr(r.facteur_croissance_observe_2e_moitie, 4)} | "
                 f"{fr(r.masse_finale / r.masse_finale_attendue, 6) if abs(r.masse_finale / r.masse_finale_attendue) < 1e3 else fr(r.masse_finale / r.masse_finale_attendue, 2, True)} |")
    L += ["", "Au-delà de la limite, le mode le plus raide (damier, (−1)^(i+j)) est amplifié d'un facteur |g| > 1 à chaque pas : "
          "max |c| explose et le champ devient négatif dès le premier pas (coefficient central < 0). "
          f"La croissance observée sur la seconde moitié rejoint |g| prédit à 0,3 % près (écart systématique de "
          f"{fr(100 * rel_g.min(), 2)} à {fr(100 * rel_g.max(), 2)} %, l'observation restant légèrement sous la prédiction). "
          f"À Δt = limite exactement, le coefficient central est nul en arithmétique exacte ; en flottants, le minimum vaut "
          f"{fr(float(inst.loc[inst.facteur_dt == 1.0, 'min_global'].iloc[0]), 2, True)}, soit "
          f"{fr(abs(float(inst.loc[inst.facteur_dt == 1.0, 'min_global'].iloc[0])) / float(inst.max_abs_initial.iloc[0]), 1, True)} × max |c0| : "
          "erreur d'arrondi, pas une perte de positivité (aucune valeur négative à 0,95 × limite). "
          "Masse : en arithmétique exacte, Σ Δ_h c = 0 quel que soit Δt, donc la masse suit (1 − λΔt)^n même au-delà de la limite "
          "(le damier est de somme nulle) ; c'est bien le cas jusqu'à 1,02 × limite (rapport 1,000000). À 1,05 et 1,10 × limite, "
          "le rapport s'écarte de 1 uniquement parce que la somme de valeurs de ±1e17 à ±1e32 perd toute précision en flottants "
          "(erreur d'arrondi ≈ 1e-16 × max |c|). Conclusion : la conservation de la masse ne détecte pas l'instabilité ; "
          "seuls la croissance de max |c| et la perte de positivité la révèlent.", "",
          f"### 4. Illustration {TAG} d'un territoire marqué (`territoire.csv`, `territoire_synthetique.png`)"]
    r = terr.iloc[0]
    L += [f"Dépôt le long d'un anneau (frontière) et à un site central, D = {r.D}, λ = {r['lambda']}, "
          f"N = {int(r.N)}, T = {fr(r['T'], 2)}. Minimum global {fr(r.min_global, 2, True)} (≥ 0) ; "
          f"écart relatif maximal au bilan de masse exact M(n+1) = (1 − λΔt) M(n) + Δt h² Σ s : {fr(r.ecart_relatif_max_bilan_masse, 1, True)} (arrondi machine) ; "
          f"masse finale {fr(r.masse_finale, 4)} contre masse stationnaire h² Σ s / λ = {fr(r.masse_stationnaire_theorique, 4)} ; "
          f"longueur de diffusion √(D/λ) = {fr(r.longueur_diffusion_sqrt_D_sur_lambda, 3)}. "
          "Paramètres arbitraires : c'est une illustration du solveur, pas un modèle calibré de marquage par de vrais loups.", "",
          MARK_END]
    return "\n".join(L)


def write_notes(path: Path, auto: str):
    head = ("# Module EDP – marquage olfactif – NOTES\n\n"
            "Équation de réaction-diffusion ∂c/∂t = D Δc − λ c + s. Le volet numérique (sections 1 à 3) vérifie le solveur "
            "contre des solutions exactes ; le volet « territoire » est une illustration SYNTHÉTIQUE à paramètres arbitraires.\n\n")
    if path.exists():
        txt = path.read_text(encoding="utf-8")
        if MARK_BEGIN in txt:
            head = txt.split(MARK_BEGIN)[0]
            tail = txt.split(MARK_END, 1)[1] if MARK_END in txt else "\n"
            path.write_text(head + auto + tail, encoding="utf-8")
            return
    path.write_text(head + auto + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        cfg = {"quick": True, "N_analytic": 32, "N_space": [8, 16, 32], "N_time": 16, "n_time": 4,
               "N_instab": 32, "n_instab": 200, "N_terr": 48, "out": ROOT / "results" / "pde" / "quick"}
    else:
        cfg = {"quick": False, "N_analytic": 64, "N_space": [8, 16, 32, 64, 128], "N_time": 32, "n_time": 7,
               "N_instab": 64, "n_instab": 400, "N_terr": 128, "out": ROOT / "results" / "pde"}
    out = cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    dur = {}
    t0 = time.perf_counter()

    t = time.perf_counter()
    an = exp_analytic(cfg)
    an.to_csv(out / "erreurs_analytiques.csv", index=False)
    dur["analytique"] = time.perf_counter() - t

    t = time.perf_counter()
    sp, tm = exp_space(cfg), exp_time(cfg)
    cb, cb2 = exp_combined(cfg, 0.5), exp_combined(cfg, 0.25)
    pd.concat([sp, tm, cb, cb2], ignore_index=True).to_csv(out / "convergence.csv", index=False)
    fig_convergence(sp, tm, cb, cb2, out)
    dur["convergence"] = time.perf_counter() - t

    t = time.perf_counter()
    inst, series, finals, lim, lim_vn = exp_instability(cfg)
    inst.to_csv(out / "instabilite.csv", index=False)
    fig_instability(inst, series, finals, lim, lim_vn, out)
    dur["instabilite"] = time.perf_counter() - t

    t = time.perf_counter()
    terr, data = exp_territory(cfg)
    terr.to_csv(out / "territoire.csv", index=False)
    fig_territory(data, out)
    dur["territoire"] = time.perf_counter() - t
    dur["total"] = time.perf_counter() - t0

    write_notes(out / "NOTES.md", notes(cfg, an, sp, tm, cb, cb2, inst, lim, lim_vn, terr, dur))
    pd.set_option("display.width", 220)
    print(an[["k", "m", "err_max", "err_max_relative", "ecart_schema_exact_max"]].to_string(index=False))
    for name, df, x, y in [("espace", sp, "h", "err_max"), ("temps", tm, "dt", "err_temps_max"),
                           ("combiné 0,5", cb, "h", "err_max"), ("combiné 0,25", cb2, "h", "err_max")]:
        p, loc = orders(df, x, y)
        print(f"ordre {name}: pente {p:.4f}, locaux {np.round(loc, 4)}")
        print(df[["N", "dt", "err_max", "err_espace_max", "err_temps_max"]].to_string(index=False))
    print(inst[["facteur_dt", "max_abs_final", "min_global", "premier_pas_negatif",
                "facteur_amplification_mode_max_predit", "facteur_croissance_observe_2e_moitie"]].to_string(index=False))
    print(f"seuil von Neumann / limite = {lim_vn / lim:.6f}")
    print(terr.T.to_string())
    print("durées : " + ", ".join(f"{k} {v:.1f} s" for k, v in dur.items()))


if __name__ == "__main__":
    main()
