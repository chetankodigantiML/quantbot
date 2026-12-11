from __future__ import annotations

import argparse
import importlib
import json
import logging
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from quantbot import evaluate as ev
from quantbot.config import MARKET_TICKER, MODEL_DIR, REPORT_DIR, SETTINGS, UNIVERSE
from quantbot.data import load_bars
from quantbot.features import FEATURES, build_features, labelled_rows
from quantbot.models import chrono_split, clf_metrics, reg_metrics, run_baselines, walk_forward_folds

log = logging.getLogger("train")
MODELS = {"xgb": ("quantbot.models", "SeedEnsemble", "XGBoost"), "resnet": ("quantbot.resnet", "ResNetEnsemble", "ResNet")}


def load_model(name: str):
    mod, cls, label = MODELS[name]
    module = importlib.import_module(mod)
    return module, getattr(module, cls), label


def fmt_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "|".join("---" for _ in df.columns) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                        for v in r.values) + " |")
    return "\n".join(lines)


def signal_stats(d: pd.DataFrame, sig: np.ndarray) -> dict:
    m = clf_metrics(d["label_up"].values, sig.astype(float), 0.5)
    return {"signals": int(sig.sum()), "precision": float(d.loc[sig, "label_up"].mean()) if sig.any() else np.nan,
            "recall": m["recall"], "f1": m["f1"],
            "mean_target": float(d.loc[sig, "target_ret"].mean()) if sig.any() else np.nan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="xgb")
    ap.add_argument("--horizon", type=int, default=SETTINGS.horizon)
    ap.add_argument("--target", choices=["excess", "raw"], default=SETTINGS.target)
    ap.add_argument("--end", default=None, help="last data date (YYYY-MM-DD); use the same value for both models")
    ap.add_argument("--quick", action="store_true", help="tiny grid for a smoke test")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    t0, h, name = time.time(), args.horizon, args.model
    module, Ensemble, label = load_model(name)
    out = lambda f: REPORT_DIR / f.format(name)

    bars = load_bars(UNIVERSE + [MARKET_TICKER], end=args.end, use_cache=not args.no_cache)
    market, stocks = bars[bars["symbol"] == MARKET_TICKER], bars[bars["symbol"] != MARKET_TICKER]
    df = labelled_rows(build_features(stocks, market, h, SETTINGS.up_threshold, target=args.target))
    mkt = market.set_index("date")["close"]
    market_fwd = mkt.shift(-h) / mkt - 1
    split = chrono_split(df, SETTINGS.train_frac, SETTINGS.val_frac, gap=h)
    log.info("%s labelled rows\n%s", f"{len(df):,}", split.describe())
    spw = float((split.train["label_up"] == 0).sum() / max((split.train["label_up"] == 1).sum(), 1))

    grid = module.QUICK_GRID if args.quick else module.GRID
    extra = {"n_epochs": 3} if args.quick and name == "resnet" else {}
    tuned = {k: module.tune(k, split.train, split.val, grid, SETTINGS.seed, spw, **extra) for k in ("clf", "reg")}
    params = {k: v[0] for k, v in tuned.items()}
    steps = {k: v[2] for k, v in tuned.items()}
    targets = {"clf": "label_up", "reg": "target_ret"}
    fit = lambda k, d, n: Ensemble.fit(k, params[k], n, d[FEATURES], d[targets[k]], SETTINGS.n_seeds, spw)

    clf, reg = fit("clf", split.train, steps["clf"]), fit("reg", split.train, steps["reg"])
    val, test = split.val.copy(), split.test.copy()
    for d in (val, test):
        d["prob_up"], d["pred_ret"] = clf.predict_proba(d[FEATURES])[:, 1], reg.predict(d[FEATURES])
    thr = float(np.quantile(val["prob_up"], 1 - SETTINGS.signal_coverage))
    cols = ["symbol", "date", "label_up", "target_ret", "fwd_ret", "prob_up", "pred_ret"]
    pd.concat([val[cols].assign(set="val"), test[cols].assign(set="test")]).to_csv(out("predictions_{}.csv"), index=False)

    rows = []
    for s, d in (("val", val), ("test", test)):
        rows += [{"model": f"{label} classifier", "task": "classification", "set": s,
                  **clf_metrics(d["label_up"].values, d["prob_up"].values, 0.5)},
                 {"model": f"{label} classifier @thr={thr:.4f}", "task": "classification", "set": s,
                  **clf_metrics(d["label_up"].values, d["prob_up"].values, thr)},
                 {"model": f"{label} regressor", "task": "regression", "set": s,
                  **reg_metrics(d["target_ret"].values, d["pred_ret"].values)}]
    allm = pd.concat([run_baselines(split, SETTINGS.seed), pd.DataFrame(rows)], ignore_index=True)
    allm.to_csv(out("metrics_{}.csv"), index=False)

    sig = ev.decide(test["prob_up"].values, test["pred_ret"].values, thr, SETTINGS.min_pred_return)
    combined = {**signal_stats(test, sig), "mean_target_all": float(test["target_ret"].mean()),
                "base_rate": float(test["label_up"].mean())}
    bt, bt_stats = ev.backtest(test, h, thr, SETTINGS.min_pred_return, SETTINGS.top_k, SETTINGS.cost_bps, market_fwd)
    bt.to_csv(out("backtest_{}.csv"))

    wf_rows = []
    for k, (tr, te) in enumerate(walk_forward_folds(df, n_folds=5, gap=h)):
        pc = fit("clf", tr, steps["clf"]).predict_proba(te[FEATURES])[:, 1]
        pr = fit("reg", tr, steps["reg"]).predict(te[FEATURES])
        m = clf_metrics(te["label_up"].values, pc)
        combo = signal_stats(te, ev.decide(pc, pr, thr, SETTINGS.min_pred_return))
        wf_rows.append({"fold": k + 1, "test_period": f"{te['date'].min():%Y-%m}..{te['date'].max():%Y-%m}",
                        "train_rows": len(tr), "test_rows": len(te),
                        **{c: m[c] for c in ("accuracy", "auc", "precision", "recall", "f1", "base_rate")},
                        "reg_ic": float(spearmanr(te["target_ret"], pr).correlation),
                        **{f"combo_{c}": v for c, v in combo.items()}, "all_mean_target": float(te["target_ret"].mean())})
        log.info("fold %d: AUC %.4f, combo signals %d", k + 1, m["auc"], combo["signals"])
    wf = pd.DataFrame(wf_rows)
    wf.to_csv(out("walk_forward_{}.csv"), index=False)

    pd.concat([tuned["clf"][3], tuned["reg"][3]]).to_csv(out("curves_{}.csv"), index=False)
    for k, kind in (("clf", "classifier"), ("reg", "regressor")):
        tuned[k][4].to_csv(out("grid_{}_" + kind + ".csv"), index=False)
    ev.importance_table(clf, reg, test, FEATURES).to_csv(out("importance_{}.csv"), index=False)

    log.info("Refitting production models on all data ...")
    for old in MODEL_DIR.glob(f"{name}_*"):
        old.unlink()
    for k, kind in (("clf", "classifier"), ("reg", "regressor")):
        fit(k, df, int(steps[k] * 1.15) + 1).save(MODEL_DIR / f"{name}_{kind}")
    meta = {"model": name, "features": FEATURES, "n_seeds": SETTINGS.n_seeds, "horizon": h, "prob_threshold": thr,
            "min_pred_return": SETTINGS.min_pred_return, "clf_params": params["clf"], "reg_params": params["reg"],
            "steps": steps, "size": clf.size(), "scale_pos_weight": spw, "data_end": str(bars["date"].max().date()),
            "trained_through": str(df["date"].max().date()), "target": args.target,
            "total_seconds": round(time.time() - t0), "universe": sorted(stocks["symbol"].unique())}
    (MODEL_DIR / f"{name}_meta.json").write_text(json.dumps(meta, indent=2))

    show = ["model", "set", "accuracy", "precision", "recall", "f1", "auc", "logloss"]
    bt_tab = pd.DataFrame(bt_stats).T.reset_index().rename(columns={"index": "portfolio"})
    best = {k: tuned[k][1] for k in tuned}
    report = f"""# QuantBot {label} - results

Generated by `train.py --model {name}` in {time.time() - t0:.0f}s on Alpaca bars through {meta['data_end']}.
Horizon {h} trading days, target **{args.target}** return, {stocks['symbol'].nunique()} stocks, {len(df):,} labelled rows.

## Data split (chronological, {h}-day gap between sets)
```
{split.describe()}
```

## Selected hyper-parameters (grid search on validation)
Classifier (val AUC {best['clf']['val_auc']:.4f}, {steps['clf']} {'trees' if name == 'xgb' else 'epochs'}): `{json.dumps(params['clf'])}`

Regressor (val IC {best['reg']['val_ic']:.4f}, {steps['reg']} {'trees' if name == 'xgb' else 'epochs'}): `{json.dumps(params['reg'])}`

{SETTINGS.n_seeds}-seed ensembles. P(up) threshold (top {SETTINGS.signal_coverage:.0%} on validation): **{thr:.4f}**

## Classification
{fmt_table(allm[allm['task'] == 'classification'][show])}

## Regression
{fmt_table(allm[allm['task'] == 'regression'][['model', 'set', 'rmse', 'rmse_zero', 'ic_spearman', 'dir_acc']])}

## Combined buy rule on the test set (P(up) >= {thr:.4f} AND predicted return >= {SETTINGS.min_pred_return:.3%})
```
{json.dumps(combined, indent=2)}
```

## Back-test (top-{SETTINGS.top_k} picks every {h} days, {SETTINGS.cost_bps:.0f} bps cost)
{fmt_table(bt_tab)}

## Walk-forward cross-validation (expanding window)
{fmt_table(wf)}
"""
    (REPORT_DIR / f"results_{name}.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
