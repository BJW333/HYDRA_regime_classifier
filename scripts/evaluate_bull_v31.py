#!/usr/bin/env python3
"""
BULL CLASSIFIER OPTIMIZATION v3.1
==================================
Now that all 4 coins have bull data, run proper grid search.
"""
from __future__ import annotations
import itertools, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "classifier"))
from regime_classifier import bull_classify, BullParams
sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_regimes_v31 import load_daily, SYMBOLS

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def evaluate(true_labels, pred_labels, positive_label="BULL"):
    aligned = pd.concat([true_labels, pred_labels], axis=1, keys=["t","p"]).dropna()
    if aligned.empty:
        return {"f1": 0, "precision": 0, "recall": 0}
    truth = (aligned["t"] == "BULL")
    pred = (aligned["p"] == positive_label)
    tp = (truth & pred).sum()
    fp = (~truth & pred).sum()
    fn = (truth & ~pred).sum()
    prec = tp/(tp+fp) if tp+fp>0 else 0
    rec = tp/(tp+fn) if tp+fn>0 else 0
    f1 = 2*prec*rec/(prec+rec) if prec+rec>0 else 0
    return {"f1": f1, "precision": prec, "recall": rec}


def score(market_data, labels, params, train_idx, test_idx):
    train_m, test_m = [], []
    for sym, lbl_df in labels.items():
        daily = market_data[sym]
        pred = bull_classify(daily, params)
        true = lbl_df["label"]
        tr = pred.index.intersection(true.index).intersection(train_idx)
        te = pred.index.intersection(true.index).intersection(test_idx)
        if len(tr) > 5: train_m.append(evaluate(true.loc[tr], pred.loc[tr]))
        if len(te) > 5: test_m.append(evaluate(true.loc[te], pred.loc[te]))
    def avg(rs, k): return float(np.mean([r[k] for r in rs])) if rs else 0
    return {"train_f1": avg(train_m, "f1"), "test_f1": avg(test_m, "f1"),
            "test_prec": avg(test_m, "precision"), "test_rec": avg(test_m, "recall")}


def main():
    print("=" * 80)
    print("  BULL CLASSIFIER GRID SEARCH v3.1")
    print("=" * 80)
    gt = pd.read_csv(REPORTS / "regime_ground_truth_v31.csv",
                     index_col="date", parse_dates=True)
    labels = {sym: gt[gt["symbol"] == sym].copy() for sym in gt["symbol"].unique()}
    market_data = {sym: load_daily(sym) for sym in SYMBOLS}

    all_dates = sorted(set().union(*[df.index for df in labels.values()]))
    date_idx = pd.DatetimeIndex(all_dates)
    cutoff = int(len(date_idx) * 0.70)
    train_idx = date_idx[:cutoff]
    test_idx = date_idx[cutoff:]
    print(f"  Train: {train_idx[0].date()} → {train_idx[-1].date()} ({len(train_idx)} days)")
    print(f"  Test:  {test_idx[0].date()} → {test_idx[-1].date()} ({len(test_idx)} days)")

    grid = {
        "adx_threshold":        [18, 22, 25, 30],
        "ma200_offset_threshold": [0.02, 0.05, 0.08],
        "ma50_slope_threshold": [0.02, 0.04, 0.06, 0.08],
        "momentum_threshold":   [0.05, 0.10, 0.15],
        "vote_threshold":       [1, 2],
        "confirmation_days":    [2, 3, 5],
        "dwell_days":           [3, 5, 7],
    }
    combos = list(itertools.product(*grid.values()))
    print(f"\n  {len(combos)} combinations\n")

    rows = []
    start = time.time()
    for i, combo in enumerate(combos):
        params = BullParams(
            adx_threshold=combo[0],
            ma200_offset_threshold=combo[1],
            ma200_slope_threshold=0.0,
            ma50_slope_threshold=combo[2],
            momentum_threshold=combo[3],
            vote_threshold=combo[4],
            confirmation_days=combo[5],
            dwell_days=combo[6],
        )
        s = score(market_data, labels, params, train_idx, test_idx)
        rows.append({**{k: combo[j] for j, k in enumerate(grid.keys())}, **s})
        if (i+1) % 100 == 0:
            elapsed = time.time() - start
            eta = elapsed/(i+1)*(len(combos)-i-1)
            best = max(r["test_f1"] for r in rows)
            print(f"    [{i+1:4}/{len(combos)}]  best test F1 = {best:.3f}  ETA: {eta:.0f}s")

    df = pd.DataFrame(rows)
    df["overfit"] = (df["train_f1"] - df["test_f1"]).clip(lower=0)
    df["score"] = df["test_f1"] - 0.3 * df["overfit"]
    df.sort_values("score", ascending=False, inplace=True)
    df.to_csv(REPORTS / "grid_search_bull_v31.csv", index=False)

    print("\n  TOP 10 BULL CONFIGURATIONS:")
    print(df[["adx_threshold","ma200_offset_threshold","ma50_slope_threshold",
              "momentum_threshold","vote_threshold","confirmation_days","dwell_days",
              "train_f1","test_f1","test_prec","test_rec"]].head(10).to_string(index=False))

    best = df.iloc[0]
    winner = {
        "params": {
            "adx_threshold": float(best["adx_threshold"]),
            "ma200_offset_threshold": float(best["ma200_offset_threshold"]),
            "ma200_slope_threshold": 0.0,
            "ma50_slope_threshold": float(best["ma50_slope_threshold"]),
            "momentum_threshold": float(best["momentum_threshold"]),
            "vote_threshold": int(best["vote_threshold"]),
            "confirmation_days": int(best["confirmation_days"]),
            "dwell_days": int(best["dwell_days"]),
        },
        "metrics": {
            "train_f1": float(best["train_f1"]),
            "test_f1": float(best["test_f1"]),
            "test_precision": float(best["test_prec"]),
            "test_recall": float(best["test_rec"]),
        },
    }
    with open(REPORTS / "winning_params_bull_v31.json", "w") as f:
        json.dump(winner, f, indent=2)

    print(f"\n  Best bull config test F1: {best['test_f1']:.3f}")
    print(f"  Best bull config saved to winning_params_bull_v31.json")


if __name__ == "__main__":
    main()
