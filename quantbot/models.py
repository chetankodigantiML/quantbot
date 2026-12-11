from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, f1_score, log_loss, mean_squared_error, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, LinearSVR

from .features import FEATURES

log = logging.getLogger(__name__)


@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def describe(self) -> str:
        d = lambda x: f"{x['date'].min().date()} -> {x['date'].max().date()} ({len(x):,} rows)"
        return f"train {d(self.train)}\nval   {d(self.val)}\ntest  {d(self.test)}"


def chrono_split(df: pd.DataFrame, train_frac: float, val_frac: float, gap: int) -> Split:
    dates = np.sort(df["date"].unique())
    t_end, v_end = int(len(dates) * train_frac), int(len(dates) * (train_frac + val_frac))
    pick = lambda d: df[df["date"].isin(d)]
    return Split(pick(dates[:t_end - gap]), pick(dates[t_end:v_end - gap]), pick(dates[v_end:]))


def walk_forward_folds(df: pd.DataFrame, n_folds: int, gap: int, min_train_frac: float = 0.4):
    dates = np.sort(df["date"].unique())
    edges = np.linspace(int(len(dates) * min_train_frac), len(dates), n_folds + 1).astype(int)
    for k in range(n_folds):
        yield df[df["date"].isin(dates[:edges[k] - gap])], df[df["date"].isin(dates[edges[k]:edges[k + 1]])]


def clf_metrics(y, p, thr: float = 0.5) -> dict:
    yhat = (p >= thr).astype(int)
    return {
        "accuracy": accuracy_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
        "logloss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
        "pos_rate_pred": float(yhat.mean()),
        "base_rate": float(np.mean(y)),
    }


def reg_metrics(y, yhat) -> dict:
    y, yhat = np.asarray(y), np.asarray(yhat)
    rmse, rmse0 = float(np.sqrt(mean_squared_error(y, yhat))), float(np.sqrt(np.mean(y ** 2)))
    return {"rmse": rmse, "rmse_zero": rmse0, "r2_vs_zero": 1 - rmse ** 2 / rmse0 ** 2,
            "ic_spearman": float(spearmanr(y, yhat).correlation), "dir_acc": float(np.mean(np.sign(y) == np.sign(yhat)))}


def run_baselines(split: Split, seed: int = 42) -> pd.DataFrame:
    sets = [("val", split.val), ("test", split.test)]
    X = lambda d: d[FEATURES].values
    clfs = {"Logistic regression (L2)": LogisticRegression(C=0.1, max_iter=2000),
            "Linear SVM": LinearSVC(C=0.01, max_iter=5000, random_state=seed)}
    regs = {"Ridge regression (L2)": Ridge(alpha=10.0),
            "Linear SVR": LinearSVR(C=0.01, epsilon=0.0, max_iter=5000, random_state=seed)}
    rows = []
    for name, est in clfs.items():
        m = make_pipeline(StandardScaler(), est).fit(X(split.train), split.train["label_up"])
        for s, d in sets:
            if hasattr(m, "predict_proba"):
                r = clf_metrics(d["label_up"].values, m.predict_proba(X(d))[:, 1])
            else:
                r = {**clf_metrics(d["label_up"].values, 1 / (1 + np.exp(-m.decision_function(X(d))))), "logloss": np.nan}
            rows.append({"model": name, "task": "classification", "set": s, **r})
    for name, est in regs.items():
        m = make_pipeline(StandardScaler(), est).fit(X(split.train), split.train["target_ret"])
        for s, d in sets:
            rows.append({"model": name, "task": "regression", "set": s, **reg_metrics(d["target_ret"].values, m.predict(X(d)))})
    return pd.DataFrame(rows)


BASE = {"clf": dict(objective="binary:logistic", eval_metric=["auc", "logloss"], tree_method="hist", n_jobs=-1),
        "reg": dict(objective="reg:squarederror", eval_metric="rmse", tree_method="hist", n_jobs=-1)}

GRID = {
    "max_depth": [2, 4, 6],
    "learning_rate": [0.02, 0.05],
    "reg_lambda": [1.0, 20.0],
    "reg_alpha": [0.0, 1.0],
    "min_child_weight": [50],
    "subsample": [0.7],
    "colsample_bytree": [0.7],
}
QUICK_GRID = {**GRID, "max_depth": [2, 4], "reg_lambda": [20.0], "reg_alpha": [0.0], "learning_rate": [0.05]}


def grid_iter(grid: dict):
    for vals in itertools.product(*grid.values()):
        yield dict(zip(grid, vals))


def _xgb(kind: str, params: dict, n: int, seed: int, spw: float, **kw):
    if kind == "clf":
        return xgb.XGBClassifier(**BASE[kind], **params, n_estimators=n, scale_pos_weight=spw, random_state=seed, **kw)
    return xgb.XGBRegressor(**BASE[kind], **params, n_estimators=n, random_state=seed, **kw)


def tune(kind: str, train: pd.DataFrame, val: pd.DataFrame, grid: dict, seed: int, spw: float = 1.0):
    target = "label_up" if kind == "clf" else "target_ret"
    Xtr, ytr, Xva, yva = train[FEATURES], train[target], val[FEATURES], val[target]
    rows, best = [], None
    for params in grid_iter(grid):
        m = _xgb(kind, params, 1500, seed, spw, early_stopping_rounds=75)
        m.fit(Xtr, ytr, eval_set=[(Xtr, ytr), (Xva, yva)], verbose=False)
        row = {**params, "best_iteration": m.best_iteration}
        if kind == "clf":
            p_tr, p_va = m.predict_proba(Xtr)[:, 1], m.predict_proba(Xva)[:, 1]
            row.update(train_auc=roc_auc_score(ytr, p_tr), val_auc=roc_auc_score(yva, p_va),
                       train_logloss=log_loss(ytr, p_tr), val_logloss=log_loss(yva, p_va))
            score = row["val_auc"]
        else:
            pv = m.predict(Xva)
            row.update(train_rmse=float(np.sqrt(mean_squared_error(ytr, m.predict(Xtr)))),
                       val_rmse=float(np.sqrt(mean_squared_error(yva, pv))), val_ic=float(spearmanr(yva, pv).correlation))
            score = row["val_ic"]
        rows.append(row)
        log.info("xgb %s %s -> %.4f iters=%d", kind, params, score, m.best_iteration)
        if best is None or score > best[0]:
            best = (score, row, m)
    _, row, m = best
    ev, metric = m.evals_result(), "logloss" if kind == "clf" else "rmse"
    curve = pd.DataFrame({"model": kind, "step": np.arange(1, len(ev["validation_0"][metric]) + 1),
                          "train": ev["validation_0"][metric], "val": ev["validation_1"][metric],
                          "best_step": m.best_iteration + 1})
    return {k: row[k] for k in grid}, row, m.best_iteration + 1, curve, pd.DataFrame(rows)


class SeedEnsemble:

    def __init__(self, models: list):
        self.models = models

    @classmethod
    def fit(cls, kind: str, params: dict, n: int, X, y, n_seeds: int, spw: float = 1.0) -> "SeedEnsemble":
        return cls([_xgb(kind, params, n, seed, spw).fit(X, y) for seed in range(n_seeds)])

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models], axis=0)

    def size(self) -> str:
        return f"{self.models[0].n_estimators} trees x {len(self.models)} seeds"

    def save(self, prefix):
        for i, m in enumerate(self.models):
            m.save_model(f"{prefix}_{i}.json")

    @classmethod
    def load(cls, prefix, kind: str, n: int) -> "SeedEnsemble":
        models = []
        for i in range(n):
            m = xgb.XGBClassifier() if kind == "clf" else xgb.XGBRegressor()
            m.load_model(f"{prefix}_{i}.json")
            models.append(m)
        return cls(models)
