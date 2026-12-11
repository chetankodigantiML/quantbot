from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 150, "savefig.bbox": "tight",
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titleweight": "bold",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False, "lines.linewidth": 2,
    "font.size": 10,
})


def decide(prob: np.ndarray, pred: np.ndarray, thr: float, min_ret: float) -> np.ndarray:
    return (prob >= thr) & (pred >= min_ret)


def backtest(test: pd.DataFrame, horizon: int, thr: float, min_ret: float, top_k: int,
             cost_bps: float, market_fwd: pd.Series) -> tuple[pd.DataFrame, dict]:
    dates = np.sort(test["date"].unique())[::horizon]
    rows = []
    for d in dates:
        day = test[test["date"] == d]
        pick = day[decide(day["prob_up"].values, day["pred_ret"].values, thr, min_ret)]
        pick = pick.nlargest(top_k, "pred_ret")
        n = len(pick)
        strat = (pick["fwd_ret"].mean() * n / top_k - cost_bps / 1e4 * n / top_k) if n else 0.0
        rows.append({"date": d, "n_picks": n, "strategy": strat,
                     "equal_weight": day["fwd_ret"].mean(),
                     "spy": market_fwd.get(pd.Timestamp(d), np.nan),
                     "hit_rate": (pick["fwd_ret"] > 0).mean() if n else np.nan})
    bt = pd.DataFrame(rows).set_index("date")
    ppy = 252 / horizon
    stats = {}
    for col in ("strategy", "equal_weight", "spy"):
        r = bt[col].fillna(0)
        eq = (1 + r).cumprod()
        years = len(r) / ppy
        stats[col] = {
            "total_return": eq.iloc[-1] - 1,
            "cagr": eq.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan,
            "sharpe": r.mean() / r.std() * np.sqrt(ppy) if r.std() > 0 else np.nan,
            "max_drawdown": (eq / eq.cummax() - 1).min(),
        }
        bt[f"{col}_equity"] = eq
    stats["strategy"]["avg_positions"] = bt["n_picks"].mean()
    stats["strategy"]["pick_hit_rate"] = bt["hit_rate"].mean()
    stats["strategy"]["periods_invested"] = float((bt["n_picks"] > 0).mean())
    s, m = bt["strategy"].fillna(0), bt["spy"].fillna(0)
    stats["strategy"]["beta_vs_spy"] = float(np.cov(s, m)[0, 1] / np.var(m, ddof=1)) if m.var() > 0 else np.nan
    return bt, stats


def permutation_importance(predict, X: pd.DataFrame, y, metric, n_repeats: int = 3, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    base = metric(y, predict(X))
    Xp = X.copy()
    out = {}
    for col in X.columns:
        orig = Xp[col].values.copy()
        drops = []
        for _ in range(n_repeats):
            Xp[col] = rng.permutation(orig)
            drops.append(base - metric(y, predict(Xp)))
        Xp[col] = orig
        out[col] = float(np.mean(drops))
    return pd.Series(out)


def importance_table(clf, reg, test: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    X = test[features].reset_index(drop=True)
    auc = permutation_importance(lambda d: clf.predict_proba(d)[:, 1], X, test["label_up"].values, roc_auc_score)
    ic = permutation_importance(lambda d: reg.predict(d), X, test["target_ret"].values,
                                lambda a, b: spearmanr(a, b).correlation)
    return pd.DataFrame({"feature": features, "clf_auc_drop": auc[features].values, "reg_ic_drop": ic[features].values})
