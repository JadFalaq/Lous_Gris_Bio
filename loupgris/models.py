"""Apprentissage supervisé sur les pas GPS réels (Latham Alberta).

Unité statistique : un pas valide k (2 h ± 15 min) d'un segment ; la décision
est prise au temps t = fin du pas k (``t_end``). La cible porte sur le pas
k + 1 du MÊME segment (il doit exister) : jamais de cible à cheval sur une
coupure.

Variables à t (``FEATURES``) : calculées uniquement à partir des pas
k - W + 1 .. k du même segment (W = ``WINDOW`` = 6 pas = 12 h), donc des
relevés de temps <= t. Aucune information postérieure à t.

Cibles à t + 1 (vitesse v du pas k + 1, en m/h) :
- ``sursaut`` : v > q80, quantile 80 % des v des cibles du TRAIN ;
- ``classe3`` : 0 si v <= q1, 1 si q1 < v <= q2, 2 sinon, (q1, q2) = tertiles
  des v des cibles du TRAIN ;
- ``logv`` : ln(1 + v).
Seuils, imputation et normalisation sont appris sur le train seul
(``Prep.fit``).

Découpages :
- ``temporal_split`` : par loup, coupure c_w au quantile ``train_frac`` des
  temps de décision ; train = échantillons dont la cible finit avant c_w ;
  test = échantillons dont la fenêtre de variables commence après
  c_w + ``purge_h``. Purge par défaut 48 h (justification dans NOTES.md :
  fenêtre 12 h + horizon 2 h, autocorrélation de la log-vitesse < 0.08 au-delà
  de 4 h ; la composante journalière (≈ 0.15 à 24 h) ne décroît pas, c'est
  une saisonnalité prévisible, pas une fuite).
- ``lowo_splits`` : leave-one-wolf-out.

Modèles : majorité (constante), persistance, logistique / softmax, Ridge,
MLP (1 couche cachée tanh) optimisé par GWO (``gwo_optimize``), MLP par
gradient (scikit-learn, Adam). Hyperparamètres FIXÉS A PRIORI (aucun réglage
sur le test, ni d'ailleurs sur une validation) : voir ``MODEL_PARAMS``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (balanced_accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, roc_auc_score)
from sklearn.neural_network import MLPClassifier, MLPRegressor

from loupgris.gwo import gwo_optimize

LOCAL_TZ = ZoneInfo("America/Edmonton")
WINDOW = 6                 # pas (12 h) de mémoire pour les variables
PURGE_H = 48.0             # purge du découpage temporel (h)
TRAIN_FRAC = 0.7
BLOCK_LEN = 12             # longueur des blocs du bootstrap (échantillons)
BURST_Q = 0.80
TARGETS = ("sursaut", "classe3", "logv")

FEATURES = (
    "logv_0", "logv_1", "logv_2", "has_lag1", "has_lag2",
    "logv_mean_w", "logv_max_w",
    "cos_turn_0", "turn_def_0", "cos_turn_mean_w",
    "straightness_w", "log_net_w", "short_0", "n_hist",
    "hour_sin", "hour_cos", "doy_sin", "doy_cos",
    "dop_end", "fix3d_end",
)

MODEL_PARAMS = {
    "logistique": {"C": 1.0, "max_iter": 5000},
    "ridge": {"alpha": 1.0},
    "mlp": {"hidden": 8, "alpha": 1e-3},            # commun aux deux MLP
    "mlp_grad": {"solver": "adam", "max_iter": 500, "learning_rate_init": 1e-3},
    "mlp_gwo": {"n_wolves": 30, "bound": 3.0},       # budget passé à part
}

GWO_BUDGET_FULL = 20_000
GWO_BUDGET_QUICK = 3_000


# ---------------------------------------------------------------------------
# Échantillons (variables à t, cible à t + 1)
# ---------------------------------------------------------------------------
def _hours(ts: pd.Series) -> np.ndarray:
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    return ((ts.dt.tz_convert("UTC") - epoch).dt.total_seconds() / 3600.0).to_numpy(float)


def build_samples(steps: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """Une ligne par pas k ayant un pas k + 1 dans le même segment.

    Colonnes d'identification : wolf_id, segment_id, step_idx, t (= t_end du
    pas k, instant de décision, UTC), t_info_start (t_start du premier pas de
    la fenêtre), t_target_end (t_end du pas k + 1), t_h / t_info_start_h /
    t_target_end_h (heures depuis 1970, pour les découpages).
    Variables : ``FEATURES`` (NaN possibles pour logv_1, logv_2,
    straightness_w : imputés par ``Prep``). Définitions (j parcourt la fenêtre
    k - window + 1 .. k restreinte au segment) :
      logv_0 = ln(1 + v_k) ; logv_1, logv_2 : idem aux pas k-1, k-2 (NaN hors
      segment) ; has_lag1/2 : indicateurs ; logv_mean_w, logv_max_w : moyenne
      et max des ln(1 + v_j) ; cos_turn_0 = cos(turn_k) (0 si indéfini) ;
      turn_def_0 : virage défini ; cos_turn_mean_w : moyenne des cos(turn_j)
      définis (0 s'il n'y en a pas) ; straightness_w = distance nette du début
      de la fenêtre à la fin du pas k / somme des step_m (NaN si somme nulle) ;
      log_net_w = ln(1 + distance nette) ; short_0 : pas k très court ;
      n_hist = nombre de pas dans la fenêtre / window ; hour_sin/cos : heure
      LOCALE (America/Edmonton) de t ; doy_sin/cos : jour de l'année local de
      t ; dop_end, fix3d_end : qualité du relevé de fin du pas k.
    Cibles brutes : v_next (m/h, pas k + 1), logv_next = ln(1 + v_next) ;
    v_now (m/h, pas k) sert à la persistance.
    """
    from loupgris.data import haversine_m

    s = steps.sort_values(["wolf_id", "t_start"], kind="stable").reset_index(drop=True)
    seg = s["segment_id"].to_numpy()
    n = len(s)
    lv = np.log1p(s["speed_m_h"].to_numpy(float))
    g = pd.Series(lv).groupby(seg)
    out = pd.DataFrame({
        "wolf_id": s["wolf_id"].to_numpy(), "segment_id": seg,
        "step_idx": s["step_idx"].to_numpy(),
    })
    out["logv_0"] = lv
    out["logv_1"] = g.shift(1).to_numpy()
    out["logv_2"] = g.shift(2).to_numpy()
    out["has_lag1"] = (~np.isnan(out["logv_1"])).astype(float)
    out["has_lag2"] = (~np.isnan(out["logv_2"])).astype(float)
    roll = g.rolling(window, min_periods=1)
    out["logv_mean_w"] = roll.mean().reset_index(level=0, drop=True).sort_index().to_numpy()
    out["logv_max_w"] = roll.max().reset_index(level=0, drop=True).sort_index().to_numpy()
    turn = s["turn_rad"].to_numpy(float)
    ct = np.cos(turn)
    out["cos_turn_0"] = np.where(np.isnan(turn), 0.0, ct)
    out["turn_def_0"] = (~np.isnan(turn)).astype(float)
    ct_s = pd.Series(ct).groupby(seg).rolling(window, min_periods=1)
    m = ct_s.mean().reset_index(level=0, drop=True).sort_index().to_numpy()
    out["cos_turn_mean_w"] = np.where(np.isnan(m), 0.0, m)
    # Distance nette depuis le début de la fenêtre.
    idx = np.arange(n)
    first_in_win = idx - np.minimum(s["step_idx"].to_numpy(), window - 1)
    net = haversine_m(s["lat_start"].to_numpy()[first_in_win], s["lon_start"].to_numpy()[first_in_win],
                      s["lat_end"].to_numpy(), s["lon_end"].to_numpy())
    path = (pd.Series(s["step_m"].to_numpy(float)).groupby(seg).rolling(window, min_periods=1).sum()
            .reset_index(level=0, drop=True).sort_index().to_numpy())
    with np.errstate(invalid="ignore", divide="ignore"):
        out["straightness_w"] = np.where(path > 0, net / path, np.nan)
    out["log_net_w"] = np.log1p(net)
    out["short_0"] = s["short_step"].to_numpy().astype(float)
    out["n_hist"] = (idx - first_in_win + 1) / window
    t_end = s["t_end"]
    loc = t_end.dt.tz_convert(LOCAL_TZ)
    hour = (loc.dt.hour + loc.dt.minute / 60 + loc.dt.second / 3600).to_numpy(float)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    doy = loc.dt.day_of_year.to_numpy(float)
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["dop_end"] = s["dop_end"].to_numpy(float)
    out["fix3d_end"] = (s["fix_type_end"].to_numpy() == 3).astype(float)
    out["t"] = t_end.to_numpy()
    out["t_info_start"] = s["t_start"].to_numpy()[first_in_win]
    out["v_now"] = s["speed_m_h"].to_numpy(float)
    # Cible : pas suivant du même segment.
    nxt_same = np.zeros(n, dtype=bool)
    nxt_same[:-1] = (seg[1:] == seg[:-1]) & (s["step_idx"].to_numpy()[1:] == s["step_idx"].to_numpy()[:-1] + 1)
    v_next = np.full(n, np.nan)
    v_next[:-1] = s["speed_m_h"].to_numpy(float)[1:]
    t_tend = pd.Series(pd.NaT, index=range(n), dtype=s["t_end"].dtype)
    t_tend.iloc[:-1] = s["t_end"].iloc[1:].to_numpy()
    out["t_target_end"] = t_tend.to_numpy()
    out["v_next"] = v_next
    out = out[nxt_same].reset_index(drop=True)
    out["logv_next"] = np.log1p(out["v_next"])
    out["logv_now"] = np.log1p(out["v_now"])
    for c in ("t", "t_info_start", "t_target_end"):
        out[c] = pd.to_datetime(out[c], utc=True)
        out[c + "_h"] = _hours(out[c])
    return out


# ---------------------------------------------------------------------------
# Découpages
# ---------------------------------------------------------------------------
def temporal_split(samples: pd.DataFrame, train_frac: float = TRAIN_FRAC,
                   purge_h: float = PURGE_H) -> tuple[np.ndarray, np.ndarray]:
    """Découpage temporel par loup avec purge.

    Pour chaque loup w : c_w = quantile ``train_frac`` (méthode « lower ») des
    temps de décision t_h. Train : t_target_end_h <= c_w (la cible est connue
    à c_w). Test : t_info_start_h >= c_w + purge_h (aucune donnée de la
    fenêtre de variables à moins de purge_h de la fin du train). Les autres
    échantillons sont écartés. Renvoie (indices train, indices test) triés.
    """
    tr, te = [], []
    for _, g in samples.groupby("wolf_id", sort=False):
        c = np.quantile(g["t_h"].to_numpy(), train_frac, method="lower")
        tr.append(g.index[g["t_target_end_h"].to_numpy() <= c])
        te.append(g.index[g["t_info_start_h"].to_numpy() >= c + purge_h])
    return np.sort(np.concatenate(tr)), np.sort(np.concatenate(te))


def lowo_splits(samples: pd.DataFrame):
    """Leave-one-wolf-out : génère (wolf_id, indices train, indices test)."""
    w = samples["wolf_id"].to_numpy()
    for wolf in pd.unique(w):
        yield wolf, np.flatnonzero(w != wolf), np.flatnonzero(w == wolf)


# ---------------------------------------------------------------------------
# Prétraitement appris sur le train seul
# ---------------------------------------------------------------------------
@dataclass
class Prep:
    """Imputation (moyenne), standardisation et seuils des cibles, appris sur le train."""

    features: tuple = FEATURES
    impute_: np.ndarray | None = None
    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None
    q80_: float | None = None
    tertiles_: tuple | None = None
    y_mean_: float | None = None
    y_std_: float | None = None
    extra: dict = field(default_factory=dict)

    def fit(self, train: pd.DataFrame) -> "Prep":
        X = train[list(self.features)].to_numpy(float)
        self.impute_ = np.nanmean(X, axis=0)
        self.impute_ = np.where(np.isnan(self.impute_), 0.0, self.impute_)
        Xi = np.where(np.isnan(X), self.impute_, X)
        self.mean_ = Xi.mean(axis=0)
        sd = Xi.std(axis=0)
        self.std_ = np.where(sd > 0, sd, 1.0)
        v = train["v_next"].to_numpy(float)
        self.q80_ = float(np.quantile(v, BURST_Q))
        self.tertiles_ = (float(np.quantile(v, 1 / 3)), float(np.quantile(v, 2 / 3)))
        y = train["logv_next"].to_numpy(float)
        self.y_mean_, self.y_std_ = float(y.mean()), float(y.std() or 1.0)
        return self

    def X(self, df: pd.DataFrame) -> np.ndarray:
        X = df[list(self.features)].to_numpy(float)
        X = np.where(np.isnan(X), self.impute_, X)
        return (X - self.mean_) / self.std_

    def burst(self, v) -> np.ndarray:
        return (np.asarray(v, float) > self.q80_).astype(int)

    def cls3(self, v) -> np.ndarray:
        v = np.asarray(v, float)
        return (v > self.tertiles_[0]).astype(int) + (v > self.tertiles_[1]).astype(int)

    def y(self, df: pd.DataFrame, target: str) -> np.ndarray:
        if target == "sursaut":
            return self.burst(df["v_next"])
        if target == "classe3":
            return self.cls3(df["v_next"])
        if target == "logv":
            return df["logv_next"].to_numpy(float)
        raise ValueError(target)


# ---------------------------------------------------------------------------
# MLP optimisé par GWO
# ---------------------------------------------------------------------------
class GWOMLP:
    """MLP à une couche cachée tanh dont les poids sont optimisés par ``gwo_optimize``.

    Sortie : 1 logit (binaire), 3 logits (softmax) ou 1 valeur (régression sur
    la cible standardisée). Objectif minimisé = perte moyenne d'entraînement
    (entropie croisée ou MSE) + alpha * 0.5 * (||W1||² + ||W2||²) / n, la même
    forme que la pénalité de scikit-learn (biais non pénalisés). Domaine des
    poids : [-bound, bound]^D. Budget d'évaluations exact (contrat GWO).
    """

    def __init__(self, task: str, hidden: int = 8, alpha: float = 1e-3, budget: int = GWO_BUDGET_FULL,
                 seed: int = 0, n_wolves: int = 30, bound: float = 3.0):
        self.task, self.hidden, self.alpha, self.budget = task, hidden, alpha, budget
        self.seed, self.n_wolves, self.bound = seed, n_wolves, bound

    def _unpack(self, w):
        d, h, o = self.d_, self.hidden, self.o_
        i = 0
        W1 = w[i:i + d * h].reshape(d, h); i += d * h
        b1 = w[i:i + h]; i += h
        W2 = w[i:i + h * o].reshape(h, o); i += h * o
        b2 = w[i:i + o]
        return W1, b1, W2, b2

    def _out(self, w, X):
        W1, b1, W2, b2 = self._unpack(w)
        return np.tanh(X @ W1 + b1) @ W2 + b2

    def _setup(self, X: np.ndarray) -> int:
        self.d_ = X.shape[1]
        self.o_ = 3 if self.task == "multi" else 1
        return (self.d_ + 1) * self.hidden + (self.hidden + 1) * self.o_

    def make_objective(self, X: np.ndarray, y: np.ndarray):
        """Objectif f(w) minimisé (perte moyenne + pénalité L2 façon scikit-learn)."""
        X = np.asarray(X, float)
        n = X.shape[0]
        self._setup(X)
        if self.task == "multi":
            Y = np.eye(3)[np.asarray(y, int)]
        else:
            yv = np.asarray(y, float).reshape(-1, 1)
        nW1 = self.d_ * self.hidden
        off2 = nW1 + self.hidden
        nW2 = self.hidden * self.o_

        def loss(w):
            z = self._out(w, X)
            if self.task == "binary":
                L = np.mean(np.logaddexp(0.0, z) - yv * z)      # log(1 + e^z) - y z
            elif self.task == "multi":
                zmax = z.max(axis=1, keepdims=True)
                lse = zmax[:, 0] + np.log(np.exp(z - zmax).sum(axis=1))
                L = np.mean(lse - (z * Y).sum(axis=1))
            else:
                L = 0.5 * np.mean((z[:, 0] - yv[:, 0]) ** 2)
            pen = np.dot(w[:nW1], w[:nW1]) + np.dot(w[off2:off2 + nW2], w[off2:off2 + nW2])
            return float(L + self.alpha * 0.5 * pen / n)

        return loss

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GWOMLP":
        X = np.asarray(X, float)
        dim = self._setup(X)
        loss = self.make_objective(X, y)
        res = gwo_optimize(loss, dim, -self.bound, self.bound, self.budget, self.seed,
                           n_wolves=self.n_wolves)
        self.w_, self.train_loss_, self.history_ = res.best_x, res.best_f, res.history
        self.n_evals_ = res.n_evals
        return self

    def decision(self, X):
        return self._out(self.w_, np.asarray(X, float))

    def predict_proba(self, X):
        z = self.decision(X)
        if self.task == "binary":
            p = 1 / (1 + np.exp(-z[:, 0]))
            return np.column_stack([1 - p, p])
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.decision(X)[:, 0]


def sklearn_mlp_vector(m) -> np.ndarray:
    """Poids d'un MLP scikit-learn (1 couche cachée) au format de ``GWOMLP``."""
    W1, W2 = m.coefs_
    b1, b2 = m.intercepts_
    return np.concatenate([W1.ravel(), b1, W2.ravel(), b2])


# ---------------------------------------------------------------------------
# Ajustement / prédiction
# ---------------------------------------------------------------------------
MODELS = ("majorite", "persistance", "lineaire", "mlp_gwo", "mlp_grad")
MODEL_LABELS = {
    "majorite": "Majorité / constante",
    "persistance": "Persistance",
    "lineaire": "Logistique / softmax / Ridge",
    "mlp_gwo": "MLP (GWO)",
    "mlp_grad": "MLP (gradient)",
}
BASELINES = ("majorite", "persistance")


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Seuil de probabilité maximisant le F1 sur (y, p) du TRAIN."""
    cand = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 99)))
    best, thr = -1.0, 0.5
    for c in cand:
        f = f1_score(y, (p >= c).astype(int), zero_division=0)
        if f > best:
            best, thr = f, float(c)
    return thr


def fit_predict(model: str, target: str, train: pd.DataFrame, test: pd.DataFrame,
                prep: Prep | None = None, seed: int = 0, gwo_budget: int = GWO_BUDGET_FULL) -> dict:
    """Ajuste ``model`` sur le train et prédit sur le test pour ``target``.

    ``prep`` (appris sur le train) est recalculé si absent. Renvoie un dict :
    - sursaut : ``score`` (proba ou score de classement), ``label`` (0/1) ;
    - classe3 : ``proba`` (n, 3), ``label`` ;
    - logv : ``pred``.
    Persistance : sursaut -> label = [v_t > q80], score = v_t ;
    classe3 -> classe de v_t (seuils du train), proba = indicatrice ;
    logv -> ln(1 + v_t). Majorité : prévalence / fréquences / moyenne du train.
    Seuil binaire des modèles probabilistes : maximise le F1 sur le train.
    """
    prep = prep or Prep().fit(train)
    ytr = prep.y(train, target)
    n = len(test)
    hp = MODEL_PARAMS["mlp"]

    if model == "majorite":
        if target == "sursaut":
            p = ytr.mean()
            return {"score": np.full(n, p), "label": np.full(n, int(p > 0.5))}
        if target == "classe3":
            fr = np.bincount(ytr, minlength=3) / len(ytr)
            return {"proba": np.tile(fr, (n, 1)), "label": np.full(n, int(np.argmax(fr)))}
        return {"pred": np.full(n, ytr.mean())}

    if model == "persistance":
        v = test["v_now"].to_numpy(float)
        if target == "sursaut":
            return {"score": v, "label": prep.burst(v)}
        if target == "classe3":
            lab = prep.cls3(v)
            return {"proba": np.eye(3)[lab], "label": lab}
        return {"pred": np.log1p(v)}

    Xtr, Xte = prep.X(train), prep.X(test)
    if target == "logv":
        ys = (ytr - prep.y_mean_) / prep.y_std_
        if model == "lineaire":
            m = Ridge(**MODEL_PARAMS["ridge"]).fit(Xtr, ys)
            z = m.predict(Xte)
        elif model == "mlp_grad":
            m = MLPRegressor(hidden_layer_sizes=(hp["hidden"],), activation="tanh", alpha=hp["alpha"],
                             random_state=seed, **MODEL_PARAMS["mlp_grad"]).fit(Xtr, ys)
            z = m.predict(Xte)
        elif model == "mlp_gwo":
            m = GWOMLP("reg", hp["hidden"], hp["alpha"], gwo_budget, seed,
                       **MODEL_PARAMS["mlp_gwo"]).fit(Xtr, ys)
            z = m.predict(Xte)
        else:
            raise ValueError(model)
        return {"pred": z * prep.y_std_ + prep.y_mean_, "model": m}

    task = "binary" if target == "sursaut" else "multi"
    if model == "lineaire":
        m = LogisticRegression(**MODEL_PARAMS["logistique"]).fit(Xtr, ytr)
    elif model == "mlp_grad":
        m = MLPClassifier(hidden_layer_sizes=(hp["hidden"],), activation="tanh", alpha=hp["alpha"],
                          random_state=seed, **MODEL_PARAMS["mlp_grad"]).fit(Xtr, ytr)
    elif model == "mlp_gwo":
        m = GWOMLP(task, hp["hidden"], hp["alpha"], gwo_budget, seed,
                   **MODEL_PARAMS["mlp_gwo"]).fit(Xtr, ytr)
    else:
        raise ValueError(model)
    Ptr, Pte = m.predict_proba(Xtr), m.predict_proba(Xte)
    if task == "binary":
        thr = best_f1_threshold(ytr, Ptr[:, 1])
        return {"score": Pte[:, 1], "label": (Pte[:, 1] >= thr).astype(int), "threshold": thr, "model": m}
    return {"proba": Pte, "label": Pte.argmax(axis=1), "model": m}


# ---------------------------------------------------------------------------
# Métriques
# ---------------------------------------------------------------------------
def _safe_auc(y, s, multi=False):
    try:
        if multi:
            return float(roc_auc_score(y, s, multi_class="ovr", average="macro", labels=[0, 1, 2]))
        return float(roc_auc_score(y, s))
    except ValueError:
        return np.nan


def metrics(target: str, y: np.ndarray, out: dict) -> dict:
    """Métriques : sursaut -> F1 (classe 1), AUC, accuracy équilibrée ;
    classe3 -> F1 macro, AUC macro un-contre-tous, accuracy équilibrée ;
    logv -> MAE, RMSE (unités : ln(1 + m/h))."""
    if target == "sursaut":
        return {"F1": f1_score(y, out["label"], zero_division=0), "AUC": _safe_auc(y, out["score"]),
                "BA": balanced_accuracy_score(y, out["label"])}
    if target == "classe3":
        return {"F1": f1_score(y, out["label"], average="macro", labels=[0, 1, 2], zero_division=0),
                "AUC": _safe_auc(y, out["proba"], multi=True),
                "BA": balanced_accuracy_score(y, out["label"])}
    return {"MAE": mean_absolute_error(y, out["pred"]),
            "RMSE": float(np.sqrt(mean_squared_error(y, out["pred"])))}


METRIC_NAMES = {"sursaut": ("F1", "AUC", "BA"), "classe3": ("F1", "AUC", "BA"), "logv": ("MAE", "RMSE")}
HIGHER_IS_BETTER = {"F1": True, "AUC": True, "BA": True, "MAE": False, "RMSE": False}


def subset_out(out: dict, idx: np.ndarray) -> dict:
    return {k: v[idx] for k, v in out.items() if isinstance(v, np.ndarray) and v.ndim >= 1}


# ---------------------------------------------------------------------------
# Bootstrap par blocs
# ---------------------------------------------------------------------------
def block_bootstrap_indices(groups: np.ndarray, block_len: int, rng: np.random.Generator) -> np.ndarray:
    """Un rééchantillon « moving block bootstrap » stratifié par groupe (loup).

    Les positions de chaque groupe (dans l'ordre fourni, supposé temporel)
    sont recouvertes par ceil(n_g / L) blocs de L positions consécutives dont
    le début est tiré uniformément dans [0, n_g - L] ; le résultat est tronqué
    à n_g. Chaque rééchantillon garde donc la taille de chaque groupe.
    """
    groups = np.asarray(groups)
    res = []
    for gval in pd.unique(groups):
        pos = np.flatnonzero(groups == gval)
        ng = len(pos)
        L = min(block_len, ng)
        nb = -(-ng // L)
        starts = rng.integers(0, ng - L + 1, size=nb)
        take = (starts[:, None] + np.arange(L)[None, :]).ravel()[:ng]
        res.append(pos[take])
    return np.concatenate(res)


# ---------------------------------------------------------------------------
# Décomposition biais-variance
# ---------------------------------------------------------------------------
def bias_variance(preds: np.ndarray, y: np.ndarray) -> dict:
    """Décomposition de la perte quadratique sur B entraînements.

    preds : (B, n) ou (B, n, K) prédictions (valeurs ou probabilités) des B
    modèles ; y : (n,) ou (n, K) (indicatrices pour les probabilités).
    Pour chaque point x : moyenne_b (f_b - y)² = (f̄ - y)² + moyenne_b (f_b - f̄)²
    (identité exacte). On renvoie la moyenne sur le test de chaque terme :
    ``perte`` = erreur quadratique (ou score de Brier) moyenne sur les b,
    ``biais2_bruit`` = (f̄ - y)² (biais² + bruit irréductible, indissociables
    sans connaître E[y|x]), ``variance`` = dispersion entre entraînements.
    """
    preds = np.asarray(preds, float)
    y = np.asarray(y, float)
    fbar = preds.mean(axis=0)
    sq = (preds - y[None]) ** 2
    b2 = (fbar - y) ** 2
    var = ((preds - fbar[None]) ** 2).mean(axis=0)
    if preds.ndim == 3:
        sq, b2, var = sq.sum(axis=2), b2.sum(axis=1), var.sum(axis=1)
    return {"perte": float(sq.mean()), "biais2_bruit": float(b2.mean()), "variance": float(var.mean())}
