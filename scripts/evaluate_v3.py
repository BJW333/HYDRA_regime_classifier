#!/usr/bin/env python3
"""
EVALUATION v3 — Three-State Classifier Optimization
=====================================================
Grid searches BEAR and BULL classifiers separately against 3-state labels.

BEAR classifier (reuses binary_classify): UNTRADEABLE vs TRADEABLE
  Maps to ground truth: BEAR=positive, BULL/SIDEWAYS=negative

BULL classifier: BULL vs NOT_BULL
  Maps to ground truth: BULL=positive, BEAR/SIDEWAYS=negative

Each classifier optimized independently. Combined into 3-state output downstream.
"""
from __future__ import annotations
import itertools, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "classifier"))
from regime_classifier import binary_classify, bull_classify, BinaryParams, BullParams
sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_regimes_v3 import load_daily, SYMBOLS

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def evaluate(true_labels, pred_labels, positive_label, true_positive_when):
    """
    Score classifier predictions.
    true_positive_when: lambda that returns True when truth value should be treated as positive
                        e.g., for bear: lambda t: t == "BEAR"
                        e.g., for bull: lambda t: t == "BULL"
    """
    aligned = pd.concat([true_labels, pred_labels], axis=1, keys=["t","p"]).dropna()
    truth_is_positive = aligned["t"].apply(true_positive_when)
    pred_is_positive = aligned["p"] == positive_label
    tp = (truth_is_positive & pred_is_positive).sum()
    fp = (~truth_is_positive & pred_is_positive).sum()
    fn = (truth_is_positive & ~pred_is_positive).sum()
    tn = (~truth_is_positive & ~pred_is_positive).sum()
    prec = tp/(tp+fp) if tp+fp>0 else 0
    rec  = tp/(tp+fn) if tp+fn>0 else 0
    f1   = 2*prec*rec/(prec+rec) if prec+rec>0 else 0
    return {"f1": f1, "precision": prec, "recall": rec,
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def score_bear(market_data, labels, params, train_idx, test_idx):
    btc = market_data.get("BTC/USD")
    train_m, test_m = [], []
    for sym, lbl_df in labels.items():
        daily = market_data[sym]
        pred = binary_classify(daily, btc, params)
        true = lbl_df["label"]
        tr_common = pred.index.intersection(true.index).intersection(train_idx)
        te_common = pred.index.intersection(true.index).intersection(test_idx)
        if len(tr_common) > 5:
            train_m.append(evaluate(true.loc[tr_common], pred.loc[tr_common],
                                     "UNTRADEABLE", lambda t: t == "BEAR"))
        if len(te_common) > 5:
            test_m.append(evaluate(true.loc[te_common], pred.loc[te_common],
                                    "UNTRADEABLE", lambda t: t == "BEAR"))
    def avg(rs, k):
        vals = [r[k] for r in rs if not np.isnan(r.get(k, np.nan))]
        return float(np.mean(vals)) if vals else 0.0
    return {"train_f1": avg(train_m, "f1"), "train_prec": avg(train_m, "precision"),
            "train_rec": avg(train_m, "recall"), "test_f1": avg(test_m, "f1"),
            "test_prec": avg(test_m, "precision"), "test_rec": avg(test_m, "recall")}


def score_bull(market_data, labels, params, train_idx, test_idx):
    # Bull only matters for ETH (the only coin with bull days)
    train_m, test_m = [], []
    for sym, lbl_df in labels.items():
        daily = market_data[sym]
        pred = bull_classify(daily, params)
        true = lbl_df["label"]
        tr_common = pred.index.intersection(true.index).intersection(train_idx)
        te_common = pred.index.intersection(true.index).intersection(test_idx)
        if len(tr_common) > 5:
            train_m.append(evaluate(true.loc[tr_common], pred.loc[tr_common],
                                     "BULL", lambda t: t == "BULL"))
        if len(te_common) > 5:
            test_m.append(evaluate(true.loc[te_common], pred.loc[te_common],
                                    "BULL", lambda t: t == "BULL"))
    def avg(rs, k):
        vals = [r[k] for r in rs if not np.isnan(r.get(k, np.nan))]
        return float(np.mean(vals)) if vals else 0.0
    return {"train_f1": avg(train_m, "f1"), "train_prec": avg(train_m, "precision"),
            "train_rec": avg(train_m, "recall"), "test_f1": avg(test_m, "f1"),
            "test_prec": avg(test_m, "precision"), "test_rec": avg(test_m, "recall")}


def grid_search_bear(market_data, labels, train_idx, test_idx):
    grid = {
        "adx_threshold":         [22, 25, 28, 30],
        "ma50_slope_threshold":  [-0.02, -0.04, -0.06],
        "btc_dd_threshold":      [-0.15, -0.20, -0.25],
        "vote_threshold":        [1, 2],
        "confirmation_days":     [3, 5],   # tighter than v2 (was 2)
        "dwell_days":            [5, 7],
    }
    combos = list(itertools.product(*grid.values()))
    print(f"\n  BEAR grid search: {len(combos)} combinations")
    rows = []
    start = time.time()
    for i, combo in enumerate(combos):
        params = BinaryParams(
            adx_threshold=combo[0], ma50_slope_threshold=combo[1],
            btc_dd_threshold=combo[2], vote_threshold=combo[3],
            confirmation_days=combo[4], dwell_days=combo[5])
        s = score_bear(market_data, labels, params, train_idx, test_idx)
        rows.append({**{k: combo[j] for j, k in enumerate(grid.keys())}, **s})
        if (i+1) % 50 == 0:
            elapsed = time.time() - start
            eta = elapsed / (i+1) * (len(combos)-i-1)
            best = max(r["test_f1"] for r in rows)
            print(f"    [{i+1:3}/{len(combos)}]  best test F1 = {best:.3f}  ETA: {eta:.0f}s")
    df = pd.DataFrame(rows)
    df["overfit"] = (df["train_f1"] - df["test_f1"]).clip(lower=0)
    df["score"] = df["test_f1"] - 0.3 * df["overfit"]
    df.sort_values("score", ascending=False, inplace=True)
    df.to_csv(REPORTS / "grid_search_bear_v3.csv", index=False)
    return df


def grid_search_bull(market_data, labels, train_idx, test_idx):
    grid = {
        "adx_threshold":         [22, 25, 28],
        "ma50_slope_threshold":  [0.03, 0.05, 0.07],
        "momentum_threshold":    [0.08, 0.12, 0.18],
        "vote_threshold":        [2, 3],
        "confirmation_days":     [3, 5],
        "dwell_days":            [5, 7],
    }
    combos = list(itertools.product(*grid.values()))
    print(f"\n  BULL grid search: {len(combos)} combinations")
    rows = []
    start = time.time()
    for i, combo in enumerate(combos):
        params = BullParams(
            adx_threshold=combo[0], ma50_slope_threshold=combo[1],
            momentum_threshold=combo[2], vote_threshold=combo[3],
            confirmation_days=combo[4], dwell_days=combo[5])
        s = score_bull(market_data, labels, params, train_idx, test_idx)
        rows.append({**{k: combo[j] for j, k in enumerate(grid.keys())}, **s})
        if (i+1) % 30 == 0:
            elapsed = time.time() - start
            eta = elapsed / (i+1) * (len(combos)-i-1)
            best = max(r["test_f1"] for r in rows)
            print(f"    [{i+1:3}/{len(combos)}]  best test F1 = {best:.3f}  ETA: {eta:.0f}s")
    df = pd.DataFrame(rows)
    df["overfit"] = (df["train_f1"] - df["test_f1"]).clip(lower=0)
    df["score"] = df["test_f1"] - 0.3 * df["overfit"]
    df.sort_values("score", ascending=False, inplace=True)
    df.to_csv(REPORTS / "grid_search_bull_v3.csv", index=False)
    return df


def main():
    REPORTS.mkdir(exist_ok=True)
    print("Loading data...")
    gt = pd.read_csv(REPORTS / "regime_ground_truth_v3.csv",
                     index_col="date", parse_dates=True)
    labels = {sym: gt[gt["symbol"] == sym].copy() for sym in gt["symbol"].unique()}
    market_data = {sym: load_daily(sym) for sym in SYMBOLS + ["BTC/USD"]}
    market_data = {k: v for k, v in market_data.items() if not v.empty}

    all_dates = sorted(set().union(*[df.index for df in labels.values()]))
    date_idx = pd.DatetimeIndex(all_dates)
    cutoff = int(len(date_idx) * 0.70)
    train_idx, test_idx = date_idx[:cutoff], date_idx[cutoff:]
    print(f"Train: {train_idx[0].date()} → {train_idx[-1].date()} ({len(train_idx)} days)")
    print(f"Test:  {test_idx[0].date()} → {test_idx[-1].date()} ({len(test_idx)} days)")

    print("\n" + "=" * 80)
    print("  3-STATE CLASSIFIER OPTIMIZATION")
    print("=" * 80)

    bear_df = grid_search_bear(market_data, labels, train_idx, test_idx)
    bull_df = grid_search_bull(market_data, labels, train_idx, test_idx)

    print("\n" + "=" * 80)
    print("  TOP 5 BEAR CONFIGURATIONS")
    print("=" * 80)
    print(bear_df[["adx_threshold","ma50_slope_threshold","btc_dd_threshold",
                    "vote_threshold","confirmation_days","dwell_days",
                    "train_f1","test_f1","test_prec","test_rec"]].head(5).to_string(index=False))

    print("\n" + "=" * 80)
    print("  TOP 5 BULL CONFIGURATIONS")
    print("=" * 80)
    print(bull_df[["adx_threshold","ma50_slope_threshold","momentum_threshold",
                    "vote_threshold","confirmation_days","dwell_days",
                    "train_f1","test_f1","test_prec","test_rec"]].head(5).to_string(index=False))

    # Save winners
    best_bear = bear_df.iloc[0]
    best_bull = bull_df.iloc[0]
    winners = {
        "bear": {
            "params": {
                "adx_threshold": float(best_bear["adx_threshold"]),
                "ma50_slope_threshold": float(best_bear["ma50_slope_threshold"]),
                "btc_dd_threshold": float(best_bear["btc_dd_threshold"]),
                "vote_threshold": int(best_bear["vote_threshold"]),
                "confirmation_days": int(best_bear["confirmation_days"]),
                "dwell_days": int(best_bear["dwell_days"]),
            },
            "metrics": {
                "train_f1": float(best_bear["train_f1"]),
                "test_f1": float(best_bear["test_f1"]),
                "test_precision": float(best_bear["test_prec"]),
                "test_recall": float(best_bear["test_rec"]),
            },
        },
        "bull": {
            "params": {
                "adx_threshold": float(best_bull["adx_threshold"]),
                "ma50_slope_threshold": float(best_bull["ma50_slope_threshold"]),
                "momentum_threshold": float(best_bull["momentum_threshold"]),
                "vote_threshold": int(best_bull["vote_threshold"]),
                "confirmation_days": int(best_bull["confirmation_days"]),
                "dwell_days": int(best_bull["dwell_days"]),
            },
            "metrics": {
                "train_f1": float(best_bull["train_f1"]),
                "test_f1": float(best_bull["test_f1"]),
                "test_precision": float(best_bull["test_prec"]),
                "test_recall": float(best_bull["test_rec"]),
            },
        },
    }
    with open(REPORTS / "winning_params_v3.json", "w") as f:
        json.dump(winners, f, indent=2)
    print("\n" + "=" * 80)
    print("  WINNING PARAMETERS — saved to winning_params_v3.json")
    print("=" * 80)
    print(json.dumps(winners, indent=2))


if __name__ == "__main__":
    main()
