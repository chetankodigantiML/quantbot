from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from quantbot import evaluate as ev
from quantbot.config import FIG_DIR, MODEL_DIR, REPORT_DIR, SETTINGS
from quantbot.models import clf_metrics, reg_metrics
from train import fmt_table

N_BOOT = 1000


def load_predictions() -> pd.DataFrame:
    keys = ["symbol", "date", "set"]
    x = pd.read_csv(REPORT_DIR / "predictions_xgb.csv", parse_dates=["date"])
    r = pd.read_csv(REPORT_DIR / "predictions_resnet.csv", parse_dates=["date"])
    if len(x) != len(r):
        raise SystemExit(f"Different row counts (XGB {len(x)}, ResNet {len(r)}): train both models with the same --end.")
    m = x.merge(r, on=keys, suffixes=("_xgb", "_resnet"), validate="one_to_one")
    if len(m) != len(x) or not np.array_equal(m["label_up_xgb"], m["label_up_resnet"]):
        raise SystemExit("Prediction files do not cover the same rows/labels: retrain both with the same --end date.")
    m = m.rename(columns={"label_up_xgb": "label_up", "target_ret_xgb": "target_ret", "fwd_ret_xgb": "fwd_ret"})
    return m.drop(columns=["label_up_resnet", "target_ret_resnet", "fwd_ret_resnet"])


def model_view(m: pd.DataFrame, name: str) -> pd.DataFrame:
    return m[["symbol", "date", "set", "label_up", "target_ret", "fwd_ret"]].assign(
        prob_up=m[f"prob_up_{name}"].values, pred_ret=m[f"pred_ret_{name}"].values)


def cm_stats(y, yhat) -> dict:
    y, yhat = np.asarray(y).astype(bool), np.asarray(yhat).astype(bool)
    tp, fp = int((y & yhat).sum()), int((~y & yhat).sum())
    fn, tn = int((y & ~yhat).sum()), int((~y & ~yhat).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "accuracy": (tp + tn) / len(y), "precision": prec,
            "recall": rec, "F1": 2 * prec * rec / (prec + rec) if tp else 0.0, "specificity": tn / (tn + fp)}


def cutoffs(test: pd.DataFrame, thr: float) -> dict:
    y, p = test["label_up"].values, test["prob_up"].values
    sig = ev.decide(p, test["pred_ret"].values, thr, SETTINGS.min_pred_return)
    return {"cutoff 0.50": cm_stats(y, p >= 0.5), "tuned cutoff (top 20%)": cm_stats(y, p >= thr),
            "buy rule (clf AND reg)": cm_stats(y, sig)}


def summarize(test: pd.DataFrame, thr: float, market_fwd: pd.Series) -> tuple[dict, pd.DataFrame]:
    y, p, r = test["label_up"].values, test["prob_up"].values, test["pred_ret"].values
    c05, ct = clf_metrics(y, p, 0.5), clf_metrics(y, p, thr)
    rg = reg_metrics(test["target_ret"].values, r)
    sig = ev.decide(p, r, thr, SETTINGS.min_pred_return)
    bt, st = ev.backtest(test, SETTINGS.horizon, thr, SETTINGS.min_pred_return, SETTINGS.top_k, SETTINGS.cost_bps,
                         market_fwd)
    s = st["strategy"]
    return {
        "AUC": c05["auc"], "accuracy @0.5": c05["accuracy"], "logloss": c05["logloss"],
        "precision @0.5": c05["precision"], "recall @0.5": c05["recall"], "F1 @0.5": c05["f1"],
        "threshold": thr, "accuracy @thr": ct["accuracy"], "precision @thr": ct["precision"],
        "recall @thr": ct["recall"], "F1 @thr": ct["f1"], "coverage @thr": ct["pos_rate_pred"],
        "reg rank IC": rg["ic_spearman"], "reg RMSE / RMSE(0)": rg["rmse"] / rg["rmse_zero"],
        "combo signals": int(sig.sum()),
        "combo precision": float(y[sig].mean()) if sig.any() else np.nan,
        "combo recall": cm_stats(y, sig)["recall"], "combo F1": cm_stats(y, sig)["F1"],
        "combo mean excess (5d)": float(test["target_ret"].values[sig].mean()) if sig.any() else np.nan,
        "backtest total return": s["total_return"], "backtest Sharpe": s["sharpe"],
        "backtest max drawdown": s["max_drawdown"], "backtest beta": s["beta_vs_spy"],
    }, bt


def bootstrap(test_x: pd.DataFrame, test_r: pd.DataFrame, thr_x: float, thr_r: float, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    dates = np.sort(test_x["date"].unique())
    by_date = {d: i for i, d in enumerate(dates)}
    di = test_x["date"].map(by_date).values
    rows_of = [np.flatnonzero(di == k) for k in range(len(dates))]
    y = test_x["label_up"].values
    px, pr = test_x["prob_up"].values, test_r["prob_up"].values
    sx = ev.decide(px, test_x["pred_ret"].values, thr_x, SETTINGS.min_pred_return)
    sr = ev.decide(pr, test_r["pred_ret"].values, thr_r, SETTINGS.min_pred_return)
    tx, tr = px >= thr_x, pr >= thr_r
    d_auc, d_prec, d_f1, d_f1c = [], [], [], []
    for _ in range(N_BOOT):
        idx = np.concatenate([rows_of[k] for k in rng.integers(0, len(dates), len(dates))])
        yy = y[idx]
        d_auc.append(roc_auc_score(yy, pr[idx]) - roc_auc_score(yy, px[idx]))
        a, b = sr[idx], sx[idx]
        d_prec.append((yy[a].mean() if a.any() else np.nan) - (yy[b].mean() if b.any() else np.nan))
        d_f1.append(cm_stats(yy, tr[idx])["F1"] - cm_stats(yy, tx[idx])["F1"])
        d_f1c.append(cm_stats(yy, a)["F1"] - cm_stats(yy, b)["F1"])
    d_auc, d_prec, d_f1, d_f1c = np.array(d_auc), np.array(d_prec), np.array(d_f1), np.array(d_f1c)
    return {
        "auc_diff": float(roc_auc_score(y, pr) - roc_auc_score(y, px)),
        "auc_ci": (float(np.percentile(d_auc, 2.5)), float(np.percentile(d_auc, 97.5))),
        "prec_diff": float(y[sr].mean() - y[sx].mean()),
        "prec_ci": (float(np.nanpercentile(d_prec, 2.5)), float(np.nanpercentile(d_prec, 97.5))),
        "f1_diff": float(cm_stats(y, tr)["F1"] - cm_stats(y, tx)["F1"]),
        "f1_ci": (float(np.percentile(d_f1, 2.5)), float(np.percentile(d_f1, 97.5))),
        "f1c_diff": float(cm_stats(y, sr)["F1"] - cm_stats(y, sx)["F1"]),
        "f1c_ci": (float(np.percentile(d_f1c, 2.5)), float(np.percentile(d_f1c, 97.5))),
    }


def latest_llm_sweeps() -> tuple[str, pd.DataFrame] | None:
    dates = sorted(p.stem.replace("decisions_resnet_", "") for p in REPORT_DIR.glob("decisions_resnet_*.csv"))
    for d in reversed(dates):
        fx = REPORT_DIR / f"decisions_xgb_{d}.csv"
        if not fx.exists():
            continue
        x = pd.read_csv(fx)
        r = pd.read_csv(REPORT_DIR / f"decisions_resnet_{d}.csv")
        m = x[["symbol", "prob_up", "pred_ret", "sentiment", "action"]].merge(
            r[["symbol", "prob_up", "pred_ret", "sentiment", "action"]], on="symbol", suffixes=(" XGB", " ResNet"))
        m["sentiment"] = m["sentiment XGB"].combine_first(m["sentiment ResNet"])
        keep = (m["action XGB"] != "-") & (m["action XGB"] != "hold") | (m["action ResNet"] != "-")
        cols = ["symbol", "prob_up XGB", "prob_up ResNet", "pred_ret XGB", "pred_ret ResNet", "sentiment",
                "action XGB", "action ResNet"]
        return d, m.loc[keep, cols].sort_values("prob_up ResNet", ascending=False)
    return None


def plot_metrics(summ: pd.DataFrame, base_rate: float, path):
    plt = ev.plt
    cols = [("AUC", 0.5, "AUC (0.5 = coin flip)"), ("precision @thr", base_rate, "Precision of top-20% picks"),
            ("combo precision", base_rate, "Precision of combined buy rule")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    colors = [ev.C1, ev.C2, ev.C4][:len(summ)]
    for ax, (col, ref, title) in zip(axes, cols):
        v = summ[col].values
        ax.bar(summ.index, v, color=colors, width=0.6)
        ax.axhline(ref, color=ev.INK2, lw=1, ls="--")
        for i, val in enumerate(v):
            ax.annotate(f"{val:.3f}", (i, val), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
        lo = min(np.nanmin(v), ref)
        ax.set(title=title, ylim=(lo - 0.02, np.nanmax(v) + 0.02))
        ax.grid(axis="x", visible=False)
    fig.suptitle("Held-out test set (dashed line = coin flip / base rate)", color=ev.INK2, fontsize=9, y=0.02)
    fig.savefig(path)
    plt.close(fig)


def plot_backtests(bts: dict, path):
    plt = ev.plt
    fig, ax = plt.subplots(figsize=(9, 4))
    first = next(iter(bts.values()))
    lines = [(f"{k}", b["strategy_equity"], c) for (k, b), c in zip(bts.items(), [ev.C1, ev.C2, ev.C4])]
    lines += [("Equal-weight universe", first["equal_weight_equity"], ev.C3), ("SPY", first["spy_equity"], ev.INK2)]
    for lab, s, c in lines:
        ax.plot(s.index, s.values, color=c, label=lab, lw=2 if lab in bts else 1.5)
        ax.annotate(f"{s.iloc[-1]:.2f}x", (s.index[-1], s.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                    color=ev.INK, fontsize=8, va="center")
    ax.set(title="Test-period back-test: top-5 picks every 5 days, 5 bps cost", ylabel="growth of $1")
    ax.legend(loc="upper left")
    fig.savefig(path)
    plt.close(fig)


def plot_walk_forward(wx: pd.DataFrame, wr: pd.DataFrame, path):
    plt = ev.plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
    x = np.arange(len(wx))
    axes[0].bar(x - 0.18, wx["auc"], 0.36, color=ev.C1, label="XGBoost")
    axes[0].bar(x + 0.18, wr["auc"], 0.36, color=ev.C2, label="ResNet")
    axes[0].axhline(0.5, color=ev.INK2, lw=1, ls="--")
    axes[0].set(title="Walk-forward AUC per fold", ylim=(0.45, 0.58), xticks=x)
    axes[1].bar(x - 0.18, (wx["combo_precision"] - wx["base_rate"]) * 100, 0.36, color=ev.C1, label="XGBoost")
    axes[1].bar(x + 0.18, (wr["combo_precision"] - wr["base_rate"]) * 100, 0.36, color=ev.C2, label="ResNet")
    axes[1].axhline(0, color=ev.INK2, lw=1)
    axes[1].set(title="Buy-rule precision minus base rate (points)", xticks=x)
    axes[2].bar(x - 0.18, wx["combo_f1"], 0.36, color=ev.C1, label="XGBoost")
    axes[2].bar(x + 0.18, wr["combo_f1"], 0.36, color=ev.C2, label="ResNet")
    axes[2].set(title="Buy-rule F1 score per fold", xticks=x, ylim=(0, max(wx["combo_f1"].max(), wr["combo_f1"].max()) * 1.25))
    for ax in axes:
        ax.set_xticklabels(wx["test_period"].str.replace("..", "\nto "), fontsize=8)
        ax.legend(loc="upper left")
        ax.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)


def plot_learning_curves(cx: pd.DataFrame, cr: pd.DataFrame, path):
    plt = ev.plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey="row")
    spec = [("clf", "Classifier: binary cross-entropy (logloss)"), ("reg", "Regressor: RMSE of 5-day excess return")]
    for row, (kind, ylab) in enumerate(spec):
        for col, (name, c, unit) in enumerate((("XGBoost", cx, "boosting round (trees)"), ("ResNet", cr, "epoch"))):
            ax = axes[row, col]
            d = c[c["model"] == kind]
            best = int(d["best_step"].iloc[0])
            ax.plot(d["step"], d["train"], color=ev.C1, label="training")
            ax.plot(d["step"], d["val"], color=ev.C2, label="validation")
            ax.axvline(best, color=ev.INK2, lw=1, ls="--")
            ax.annotate(f"early stop: {best}", (best, 1), xycoords=("data", "axes fraction"), xytext=(4, -12),
                        textcoords="offset points", color=ev.INK2, fontsize=8)
            ax.set(title=f"{name} {'classifier' if kind == 'clf' else 'regressor'}", xlabel=unit)
            if col == 0:
                ax.set_ylabel(ylab, fontsize=9)
            ax.legend(loc="center right")
    fig.suptitle("Learning curves: training keeps improving while validation stops early", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(test_x: pd.DataFrame, test_r: pd.DataFrame, thr_x: float, thr_r: float, path):
    plt = ev.plt
    from sklearn.metrics import confusion_matrix
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 7.6))
    cases = [(test_x, 0.5, "XGBoost", "threshold 0.50"), (test_x, thr_x, "XGBoost", f"tuned threshold {thr_x:.3f}"),
             (test_r, 0.5, "ResNet", "threshold 0.50"), (test_r, thr_r, "ResNet", f"tuned threshold {thr_r:.3f}")]
    for ax, (t, thr, name, lab) in zip(axes.ravel(), cases):
        y, yhat = t["label_up"].values, (t["prob_up"].values >= thr).astype(int)
        cm = confusion_matrix(y, yhat)
        ax.imshow(cm, cmap="Blues" if name == "XGBoost" else "Oranges")
        ax.grid(False)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}\n({v / cm.sum():.1%})", ha="center", va="center",
                    color="white" if (v - cm.min()) > 0.5 * (cm.max() - cm.min()) else ev.INK, fontsize=9)
        prec = y[yhat == 1].mean() if yhat.any() else np.nan
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["down", "up"], yticklabels=["down", "up"],
               xlabel="predicted", ylabel="actual", title=f"{name}, {lab}\nprecision {prec:.3f}, accuracy {(y == yhat).mean():.3f}")
    fig.suptitle("Test-set confusion matrices", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_precision_coverage(views: dict, base_rate: float, path):
    plt = ev.plt
    cov = np.linspace(0.02, 1.0, 50)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, s in zip(axes, ("val", "test")):
        for (name, v), c in zip(views.items(), (ev.C1, ev.C2)):
            d = v[v["set"] == s].sort_values("prob_up", ascending=False)
            y = d["label_up"].values
            prec = [y[:max(int(len(y) * q), 1)].mean() for q in cov]
            ax.plot(cov * 100, prec, color=c, label=name)
        ax.axhline(base_rate if s == "test" else views["XGBoost"].query("set == 'val'")["label_up"].mean(),
                   color=ev.INK2, lw=1, ls="--")
        ax.axvline(SETTINGS.signal_coverage * 100, color=ev.INK2, lw=1, ls=":")
        ax.annotate("buy threshold\n(top 20%)", (SETTINGS.signal_coverage * 100, 1), xycoords=("data", "axes fraction"),
                    xytext=(4, -24), textcoords="offset points", color=ev.INK2, fontsize=8)
        ax.set(title=f"{'Validation' if s == 'val' else 'Test'} set", xlabel="% of stock-days flagged (most confident first)")
        ax.legend(loc="upper right")
    axes[0].set_ylabel("precision (share that beat SPY)")
    fig.suptitle("Precision vs. how many picks the model makes (dashed = base rate)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_deciles(test_x: pd.DataFrame, test_r: pd.DataFrame, path):
    plt = ev.plt
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for k, (t, name, c) in enumerate(((test_x, "XGBoost", ev.C1), (test_r, "ResNet", ev.C2))):
        q = pd.qcut(t["pred_ret"].rank(method="first"), 10, labels=range(1, 11))
        m = t["target_ret"].groupby(q, observed=True).mean() * 100
        ax.bar(np.arange(1, 11) + (k - 0.5) * 0.38, m.values, width=0.38, color=c, label=name)
    ax.axhline(0, color=ev.INK2, lw=1)
    ax.set(title="Regressors: actual 5-day excess return by predicted-return decile (test set)",
           xlabel="predicted-return decile (1 = lowest, 10 = highest)", ylabel="mean actual excess return (%)",
           xticks=range(1, 11))
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)


def plot_capacity(gx: pd.DataFrame, gr: pd.DataFrame, path):
    plt = ev.plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    g = gx.groupby("max_depth")[["train_auc", "val_auc"]].mean()
    axes[0].plot(g.index, g["train_auc"], marker="o", ms=7, color=ev.C1, label="training AUC")
    axes[0].plot(g.index, g["val_auc"], marker="o", ms=7, color=ev.C2, label="validation AUC")
    axes[0].set(title="XGBoost: deeper trees", xlabel="max tree depth", xticks=list(g.index))
    g = gr.groupby("n_params")[["train_auc", "val_auc", "n_chans1", "n_blocks"]].mean().sort_index()
    x = np.arange(len(g))
    axes[1].plot(x, g["train_auc"], marker="o", ms=7, color=ev.C1, label="training AUC")
    axes[1].plot(x, g["val_auc"], marker="o", ms=7, color=ev.C2, label="validation AUC")
    axes[1].set(title="ResNet: bigger networks", xticks=x)
    axes[1].set_xticklabels([f"{int(w)} ch x {int(b)} blocks\n{n / 1e3:.0f}k weights"
                             for n, w, b in zip(g.index, g["n_chans1"], g["n_blocks"])], fontsize=8)
    axes[0].set_ylabel("AUC (mean over grid)")
    for ax in axes:
        ax.axhline(0.5, color=ev.INK2, lw=1, ls="--")
        ax.legend(loc="upper left")
    fig.suptitle("Model capacity vs. training and validation AUC (gap = overfitting)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_importance(ix: pd.DataFrame, ir: pd.DataFrame, path, top: int = 15):
    plt = ev.plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8))
    for ax, col, title, scale, unit in ((axes[0], "clf_auc_drop", "Classifiers: AUC lost when the feature is shuffled", 1000, "AUC drop (x 1000)"),
                                        (axes[1], "reg_ic_drop", "Regressors: rank IC lost when the feature is shuffled", 1000, "IC drop (x 1000)")):
        d = pd.DataFrame({"XGBoost": ix.set_index("feature")[col], "ResNet": ir.set_index("feature")[col]}) * scale
        d = d.loc[d.mean(axis=1).sort_values().index[-top:]]
        y = np.arange(len(d))
        ax.barh(y + 0.2, d["XGBoost"], 0.4, color=ev.C1, label="XGBoost")
        ax.barh(y - 0.2, d["ResNet"], 0.4, color=ev.C2, label="ResNet")
        ax.axvline(0, color=ev.INK2, lw=1)
        ax.set(yticks=y, title=title, xlabel=unit)
        ax.set_yticklabels(d.index, fontsize=8)
        ax.legend(loc="lower right")
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Permutation importance on the test set (top {top} features)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_agreement(test_x: pd.DataFrame, test_r: pd.DataFrame, thr_x: float, thr_r: float, path):
    plt = ev.plt
    fig, ax = plt.subplots(figsize=(5.8, 5))
    hb = ax.hexbin(test_x["prob_up"], test_r["prob_up"], gridsize=45, cmap="Purples", mincnt=1)
    ax.axvline(thr_x, color=ev.C1, lw=1.2, ls="--")
    ax.axhline(thr_r, color=ev.C2, lw=1.2, ls="--")
    rho = spearmanr(test_x["prob_up"], test_r["prob_up"]).correlation
    ax.set(xlabel="XGBoost P(beats SPY)", ylabel="ResNet P(beats SPY)",
           title=f"Do the models agree? (test set, rank corr {rho:.2f})")
    ax.annotate("both say buy", (1, 1), xycoords="axes fraction", xytext=(-6, -14), textcoords="offset points",
                ha="right", color=ev.INK2, fontsize=8)
    ax.grid(False)
    fig.colorbar(hb, ax=ax, label="stock-days")
    fig.savefig(path)
    plt.close(fig)


def plot_f1(cx: dict, cr: dict, path):
    plt = ev.plt
    metrics = ["accuracy", "precision", "recall", "F1"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    x = np.arange(len(metrics))
    for ax, key in zip(axes, cx):
        for k, (d, name, c) in enumerate(((cx[key], "XGBoost", ev.C1), (cr[key], "ResNet", ev.C2))):
            v = [d[m] for m in metrics]
            ax.bar(x + (k - 0.5) * 0.38, v, 0.38, color=c, label=name)
            for i, val in enumerate(v):
                ax.annotate(f"{val:.3f}", (x[i] + (k - 0.5) * 0.38, val), xytext=(0, 3), textcoords="offset points",
                            ha="center", fontsize=7)
        ax.set(title=key, xticks=x, ylim=(0, 0.75))
        ax.set_xticklabels(metrics)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper right")
    fig.suptitle("Test set: confusion-matrix metrics at each decision rule", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_precision_recall(test_x: pd.DataFrame, test_r: pd.DataFrame, thr_x: float, thr_r: float, path):
    plt = ev.plt
    from sklearn.metrics import precision_recall_curve
    fig, ax = plt.subplots(figsize=(7.5, 5))
    rr = np.linspace(0.01, 1, 200)
    for f in (0.3, 0.4, 0.5, 0.6, 0.7):
        pp = f * rr / (2 * rr - f)
        ok = (pp > 0) & (pp <= 1)
        ax.plot(rr[ok], pp[ok], color=ev.GRID, lw=1, zorder=0)
        ptop = 0.61
        ax.annotate(f"F1={f}", (f * ptop / (2 * ptop - f), ptop), xytext=(3, 0), textcoords="offset points",
                    color=ev.INK2, fontsize=7)
    for t, thr, name, c in ((test_x, thr_x, "XGBoost", ev.C1), (test_r, thr_r, "ResNet", ev.C2)):
        y, p = t["label_up"].values, t["prob_up"].values
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, color=c, label=name)
        for cut, mk in ((0.5, "o"), (thr, "s")):
            s = cm_stats(y, p >= cut)
            ax.plot(s["recall"], s["precision"], mk, color=c, ms=8, mec="white")
    ax.plot([], [], "o", color=ev.INK2, label="cutoff 0.50")
    ax.plot([], [], "s", color=ev.INK2, label="tuned cutoff (top 20%)")
    ax.axhline(test_x["label_up"].mean(), color=ev.INK2, lw=1, ls="--")
    ax.set(title="Precision vs. recall trade-off (test set, grey lines = equal F1)", xlabel="recall",
           ylabel="precision", xlim=(0, 1), ylim=(0.45, 0.62))
    ax.legend(loc="lower left")
    fig.savefig(path)
    plt.close(fig)


def main():
    m = load_predictions()
    meta_x, meta_r = (json.loads((MODEL_DIR / f"{n}_meta.json").read_text()) for n in ("xgb", "resnet"))
    vx, vr = model_view(m, "xgb"), model_view(m, "resnet")
    test_x, test_r = (v[v["set"] == "test"].reset_index(drop=True) for v in (vx, vr))
    thr_x, thr_r = meta_x["prob_threshold"], meta_r["prob_threshold"]

    blend = vx.copy()
    blend["prob_up"] = (vx["prob_up"].values + vr["prob_up"].values) / 2
    blend["pred_ret"] = (vx["pred_ret"].values + vr["pred_ret"].values) / 2
    val_b, test_b = blend[blend["set"] == "val"], blend[blend["set"] == "test"].reset_index(drop=True)
    thr_b = float(np.quantile(val_b["prob_up"], 1 - SETTINGS.signal_coverage))

    market_fwd = pd.read_csv(REPORT_DIR / "backtest_xgb.csv", parse_dates=["date"]).set_index("date")["spy"]

    rows, bts = {}, {}
    for name, t, thr in (("XGBoost", test_x, thr_x), ("ResNet", test_r, thr_r), ("Average of both", test_b, thr_b)):
        rows[name], bts[name] = summarize(t, thr, market_fwd)
    summ = pd.DataFrame(rows).T
    ew = bts["XGBoost"]["equal_weight_equity"].iloc[-1] - 1
    spy = bts["XGBoost"]["spy_equity"].iloc[-1] - 1
    base_rate = float(test_x["label_up"].mean())

    boot = bootstrap(test_x, test_r, thr_x, thr_r)
    rho_p = spearmanr(test_x["prob_up"], test_r["prob_up"]).correlation
    rho_r = spearmanr(test_x["pred_ret"], test_r["pred_ret"]).correlation
    sx = ev.decide(test_x["prob_up"].values, test_x["pred_ret"].values, thr_x, SETTINGS.min_pred_return)
    sr = ev.decide(test_r["prob_up"].values, test_r["pred_ret"].values, thr_r, SETTINGS.min_pred_return)
    overlap = (sx & sr).sum() / max((sx | sr).sum(), 1)

    wx, wr = (pd.read_csv(REPORT_DIR / f"walk_forward_{n}.csv") for n in ("xgb", "resnet"))
    wf = pd.DataFrame({
        "fold": wx["fold"], "test_period": wx["test_period"], "base_rate": wx["base_rate"],
        "AUC XGB": wx["auc"], "AUC ResNet": wr["auc"],
        "F1@0.5 XGB": wx["f1"], "F1@0.5 ResNet": wr["f1"],
        "combo prec XGB": wx["combo_precision"], "combo prec ResNet": wr["combo_precision"],
        "combo recall XGB": wx["combo_recall"], "combo recall ResNet": wr["combo_recall"],
        "combo F1 XGB": wx["combo_f1"], "combo F1 ResNet": wr["combo_f1"],
        "combo excess XGB": wx["combo_mean_target"], "combo excess ResNet": wr["combo_mean_target"],
    })
    wins = int((wr["auc"] > wx["auc"]).sum())
    beat_x = int((wx["combo_precision"] > wx["base_rate"]).sum())
    beat_r = int((wr["combo_precision"] > wr["base_rate"]).sum())
    f1_wins = int((wr["combo_f1"] > wx["combo_f1"]).sum())

    gx, gr = (pd.read_csv(REPORT_DIR / f"grid_{n}_classifier.csv") for n in ("xgb", "resnet"))

    plot_metrics(summ, base_rate, FIG_DIR / "compare_test_metrics.png")
    plot_backtests(bts, FIG_DIR / "compare_backtest.png")
    plot_walk_forward(wx, wr, FIG_DIR / "compare_walk_forward.png")
    plot_learning_curves(pd.read_csv(REPORT_DIR / "curves_xgb.csv"), pd.read_csv(REPORT_DIR / "curves_resnet.csv"),
                         FIG_DIR / "compare_learning_curves.png")
    plot_confusion(test_x, test_r, thr_x, thr_r, FIG_DIR / "compare_confusion.png")
    plot_precision_coverage({"XGBoost": vx, "ResNet": vr}, base_rate, FIG_DIR / "compare_precision_coverage.png")
    plot_deciles(test_x, test_r, FIG_DIR / "compare_deciles.png")
    plot_capacity(gx, gr, FIG_DIR / "compare_capacity.png")
    plot_importance(pd.read_csv(REPORT_DIR / "importance_xgb.csv"), pd.read_csv(REPORT_DIR / "importance_resnet.csv"),
                    FIG_DIR / "compare_importance.png")
    plot_agreement(test_x, test_r, thr_x, thr_r, FIG_DIR / "compare_agreement.png")
    cut_x, cut_r = cutoffs(test_x, thr_x), cutoffs(test_r, thr_r)
    plot_f1(cut_x, cut_r, FIG_DIR / "compare_f1.png")
    plot_precision_recall(test_x, test_r, thr_x, thr_r, FIG_DIR / "compare_precision_recall.png")
    cm_rows = [{"model": n, "decision rule": k, **v} for n, c in (("XGBoost", cut_x), ("ResNet", cut_r)) for k, v in c.items()]
    cm_tab = pd.DataFrame(cm_rows).sort_values(["decision rule", "model"], kind="stable")
    cm_tab.to_csv(REPORT_DIR / "comparison_confusion_f1.csv", index=False)

    pct = {"combo mean excess (5d)", "backtest total return", "backtest max drawdown", "coverage @thr"}
    show = summ.copy().astype(object)
    for c in show.columns:
        show[c] = [(f"{v:+.2%}" if c in pct else (f"{int(v):,}" if c == "combo signals" else f"{v:.4f}"))
                   for v in summ[c]]
    show = show.T.reset_index().rename(columns={"index": "metric"})

    better_auc = "ResNet" if boot["auc_diff"] > 0 else "XGBoost"
    sig_auc = boot["auc_ci"][0] > 0 or boot["auc_ci"][1] < 0
    verdict = (f"On the held-out test set {better_auc} has the higher AUC by {abs(boot['auc_diff']):.4f}. "
               f"The 95% bootstrap interval for (ResNet - XGBoost) is "
               f"[{boot['auc_ci'][0]:+.4f}, {boot['auc_ci'][1]:+.4f}], so the gap is "
               f"{'statistically clear' if sig_auc else 'within noise: the two models are not reliably different'}.")

    llm = latest_llm_sweeps()
    if llm:
        llm_txt = (f"Latest day with both sweeps: **{llm[0]}**. Both bots send the same Qwen sentiment score for a "
                   f"stock (one LLM call per stock per day), so the LLM layer can only change *which* model's "
                   f"candidates get vetoed or re-ranked.\n\n{fmt_table(llm[1])}")
    else:
        llm_txt = "No day has both sweeps yet: run `run_daily.py` and `run_daily.py --model resnet`."

    report = f"""# XGBoost vs. ResNet - comparison

Both models use the same {len(meta_x['features'])} features, the same Alpaca bars (through {meta_r['data_end']}),
the same chronological 70/15/15 split with a {SETTINGS.horizon}-day embargo, the same top-{SETTINGS.signal_coverage:.0%}
threshold rule, the same {SETTINGS.n_seeds}-seed ensembling, the same combined buy rule, the same back-test and the same
5-fold walk-forward CV. `compare.py` checks that both prediction files cover exactly the same
{len(test_x):,} test rows before comparing anything.

## Verdict
{verdict}

* Buy-rule precision: XGBoost {summ.loc['XGBoost', 'combo precision']:.3f}, ResNet {summ.loc['ResNet', 'combo precision']:.3f}
  (base rate {base_rate:.3f}). Difference (ResNet - XGBoost) {boot['prec_diff']:+.3f},
  95% interval [{boot['prec_ci'][0]:+.3f}, {boot['prec_ci'][1]:+.3f}].
* F1 at the tuned cutoff: XGBoost {summ.loc['XGBoost', 'F1 @thr']:.3f}, ResNet {summ.loc['ResNet', 'F1 @thr']:.3f};
  difference {boot['f1_diff']:+.3f}, 95% interval [{boot['f1_ci'][0]:+.3f}, {boot['f1_ci'][1]:+.3f}].
  Buy-rule F1: XGBoost {summ.loc['XGBoost', 'combo F1']:.3f}, ResNet {summ.loc['ResNet', 'combo F1']:.3f};
  difference {boot['f1c_diff']:+.3f}, 95% interval [{boot['f1c_ci'][0]:+.3f}, {boot['f1c_ci'][1]:+.3f}].
  F1 is low for both by design: the buy rule flags only ~20% of stock-days, so recall is capped near 0.2-0.25.
* Walk-forward: ResNet had the higher AUC in **{wins} of 5** folds. The buy rule beat the base rate in
  {beat_x}/5 folds for XGBoost and {beat_r}/5 for ResNet. ResNet had the higher buy-rule F1 in {f1_wins} of 5 folds.
* Do they find the same thing? Rank correlation of the two models' P(up) on the test set: **{rho_p:.2f}**
  (predicted return: {rho_r:.2f}). Their buy signals overlap {overlap:.0%} (shared / either).
* Averaging both models gives the "Average of both" column - a cheap check of whether they add up to more.
* Back-test reference for the same period: equal-weight universe {ew:+.1%}, SPY {spy:+.1%}.

## Held-out test set (bootstrap: {N_BOOT} resamples of test dates)
{fmt_table(show, floatfmt="{}")}

## Confusion matrix and F1 (test set, Lecture 5 definitions)
TP = flagged and beat SPY, FP = flagged but lagged SPY (a losing buy), FN = beat SPY but not flagged, TN = correctly
left out. Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2PR/(P+R), specificity = TN/(TN+FP).
{fmt_table(cm_tab.astype(object))}

## Walk-forward cross-validation (expanding window, same folds)
{fmt_table(wf)}

## Model size and training time
| | XGBoost | ResNet |
|---|---|---|
| classifier size | {meta_x['size']} | {meta_r['size']} |
| full training script (tuning, CV, refit) | {meta_x['total_seconds']} s | {meta_r['total_seconds']} s |
| hyper-parameter grid | {len(gx)} combos | {len(gr)} combos |

## LLM layer (live daily sweeps)
The LLM cannot be back-tested here: it would need the headlines as they were on each past day and about a minute
of Qwen time per stock-day. It is compared on the live sweeps instead.

{llm_txt}

## Figures
![learning curves](figures/compare_learning_curves.png)
![capacity](figures/compare_capacity.png)
![test metrics](figures/compare_test_metrics.png)
![confusion matrices](figures/compare_confusion.png)
![F1 and confusion-matrix metrics](figures/compare_f1.png)
![precision vs recall](figures/compare_precision_recall.png)
![precision vs coverage](figures/compare_precision_coverage.png)
![deciles](figures/compare_deciles.png)
![importance](figures/compare_importance.png)
![agreement](figures/compare_agreement.png)
![back-test](figures/compare_backtest.png)
![walk-forward](figures/compare_walk_forward.png)
"""
    (REPORT_DIR / "comparison.md").write_text(report)
    summ.to_csv(REPORT_DIR / "comparison_test_metrics.csv")
    print(report.split("## Figures")[0])


if __name__ == "__main__":
    main()
