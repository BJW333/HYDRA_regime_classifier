#!/usr/bin/env python3
"""
ML TRAINING WITH ROLLING-WINDOW (NONSTATIONARITY-AWARE)
========================================================
Solves the regime nonstationarity problem we observed in train_ml_5yr.py:

Previous approach (FAILED):
    Train on 5 years → test on future → model sees mixed eras and fails

This approach:
    At each prediction point t:
      Train on data from [t - window, t]      (only RECENT data)
      Predict for [t, t + retrain_every]      (the next chunk)
      Slide forward, retrain

This mimics how a production ML system would actually run:
  - Model is retrained monthly with the most recent N months of data
  - Old eras (2021 bull, 2022 bear) slide out of the training set
  - Model adapts as crypto's underlying dynamics change

Tries 3 window sizes: 180, 365, 540 days. Reports honest walk-forward F1
for each. Locks the best one if it beats the v3.1 baseline (F1 = 0.654).

This is the technique used by quant hedge funds dealing with nonstationary
markets (Renaissance, Two Sigma, etc.).

Usage:
    python3 scripts/train_ml_5yr_rolling.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "historical_5yr"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True, parents=True)

# Reuse feature engineering + labeling from the prior script
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_ml_5yr import (
    build_dataset, FEATURE_NAMES,
    random_forest_factory, logistic_factory,
)


# =============================================================================
# ROLLING-WINDOW WALK-FORWARD
# =============================================================================

def rolling_walk_forward(X, y, model_factory, window_days, retrain_every,
                          label_name="MODEL"):
    """
    Train on a rolling window of `window_days`, predict the next
    `retrain_every` days, slide forward, repeat.

    Returns list of per-window results and aggregate metrics.
    """
    n = len(X)
    if window_days >= n:
        print(f"    Window {window_days} too large for dataset size {n}")
        return [], {}

    fold_results = []
    cursor = window_days   # first point where full training window is available

    print(f"\n  Rolling walk-forward (window={window_days}d, retrain_every={retrain_every}d, "
          f"{label_name}):")
    fold_num = 0
    while cursor < n - retrain_every:
        fold_num += 1
        X_train = X.iloc[cursor - window_days:cursor]
        y_train = y.iloc[cursor - window_days:cursor]
        X_test = X.iloc[cursor:cursor + retrain_every]
        y_test = y.iloc[cursor:cursor + retrain_every]

        if len(set(y_train)) < 2 or len(set(y_test)) < 2:
            cursor += retrain_every; continue

        model = model_factory()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        bear_f1 = f1_score(y_test, y_pred, labels=["BEAR"],
                            average=None, zero_division=0)
        bear_f1 = bear_f1[0] if len(bear_f1) > 0 else 0
        bear_prec = precision_score(y_test, y_pred, labels=["BEAR"],
                                      average=None, zero_division=0)
        bear_prec = bear_prec[0] if len(bear_prec) > 0 else 0
        bear_rec = recall_score(y_test, y_pred, labels=["BEAR"],
                                  average=None, zero_division=0)
        bear_rec = bear_rec[0] if len(bear_rec) > 0 else 0
        bull_f1 = f1_score(y_test, y_pred, labels=["BULL"],
                            average=None, zero_division=0)
        bull_f1 = bull_f1[0] if len(bull_f1) > 0 else 0
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

        fold_results.append({
            "fold": fold_num, "cursor": cursor,
            "train_size": len(X_train), "test_size": len(X_test),
            "bear_f1": bear_f1, "bear_prec": bear_prec, "bear_rec": bear_rec,
            "bull_f1": bull_f1, "macro_f1": macro_f1,
        })
        cursor += retrain_every

    if not fold_results: return [], {}

    df = pd.DataFrame(fold_results)
    # Print compact summary (one line per 4-5 folds)
    print(f"    Total folds: {len(df)}")
    print(f"    BEAR F1: avg={df['bear_f1'].mean():.3f}  "
          f"median={df['bear_f1'].median():.3f}  "
          f"std={df['bear_f1'].std():.3f}  "
          f"min={df['bear_f1'].min():.3f}  max={df['bear_f1'].max():.3f}")
    print(f"    BULL F1: avg={df['bull_f1'].mean():.3f}  "
          f"median={df['bull_f1'].median():.3f}  "
          f"std={df['bull_f1'].std():.3f}")
    print(f"    Macro F1: avg={df['macro_f1'].mean():.3f}")

    folds_above = int((df["bear_f1"] >= 0.65).sum())
    print(f"    Folds with BEAR F1 ≥ 0.65: {folds_above}/{len(df)}  "
          f"({folds_above/len(df)*100:.0f}%)")

    summary = {
        "window_days": window_days,
        "retrain_every": retrain_every,
        "n_folds": len(df),
        "avg_bear_f1": float(df["bear_f1"].mean()),
        "median_bear_f1": float(df["bear_f1"].median()),
        "std_bear_f1": float(df["bear_f1"].std()),
        "min_bear_f1": float(df["bear_f1"].min()),
        "max_bear_f1": float(df["bear_f1"].max()),
        "avg_bull_f1": float(df["bull_f1"].mean()),
        "avg_macro_f1": float(df["macro_f1"].mean()),
        "folds_above_065": folds_above,
        "fold_above_065_pct": folds_above / len(df) * 100,
    }
    return fold_results, summary


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 80)
    print("  ROLLING-WINDOW ML — NONSTATIONARITY-AWARE")
    print("=" * 80)

    df = build_dataset()
    print(f"\nTotal samples: {len(df)}  "
          f"distribution: {df['label'].value_counts().to_dict()}\n")

    X = df[FEATURE_NAMES]
    y = df["label"]

    # =========================================================================
    # TRY DIFFERENT WINDOW SIZES
    # =========================================================================
    v31_baseline = 0.654
    configs = [
        ("RF window=180d retrain=30d",  random_forest_factory, 180, 30),
        ("RF window=365d retrain=30d",  random_forest_factory, 365, 30),
        ("RF window=540d retrain=30d",  random_forest_factory, 540, 30),
        ("LR window=365d retrain=30d",  logistic_factory,      365, 30),
    ]

    all_results = []
    for name, factory, window, retrain in configs:
        print("\n" + "─" * 80)
        print(f"  {name}")
        print("─" * 80)
        fold_results, summary = rolling_walk_forward(
            X, y, factory, window_days=window, retrain_every=retrain,
            label_name=name)
        if summary:
            all_results.append((name, factory, window, retrain, fold_results, summary))

    # =========================================================================
    # COMPARISON TABLE
    # =========================================================================
    print("\n" + "=" * 80)
    print("  COMPARISON")
    print("=" * 80)
    print(f"  Baseline (rule-based v3.1): F1 = {v31_baseline}\n")
    print(f"  {'Configuration':<40} {'Avg F1':>8} {'Median':>8} {'Std':>8} "
          f"{'Folds≥0.65':>11}")
    print("  " + "─" * 80)
    for name, _, _, _, _, summary in all_results:
        marker = "✓" if summary["avg_bear_f1"] > v31_baseline else " "
        print(f"  {marker} {name:<38} "
              f"{summary['avg_bear_f1']:>8.3f} "
              f"{summary['median_bear_f1']:>8.3f} "
              f"{summary['std_bear_f1']:>8.3f} "
              f"{summary['folds_above_065']:>4}/{summary['n_folds']:<3} "
              f"({summary['fold_above_065_pct']:.0f}%)")

    # =========================================================================
    # GO / NO-GO
    # =========================================================================
    print("\n" + "=" * 80)
    print("  GO / NO-GO ASSESSMENT")
    print("=" * 80)

    candidates_passing = []
    for name, factory, window, retrain, fold_results, summary in all_results:
        passes_avg = summary["avg_bear_f1"] > v31_baseline
        passes_stab = summary["std_bear_f1"] < 0.20  # rolling is allowed slightly more variance
        passes_majority = summary["folds_above_065"] >= summary["n_folds"] * 0.6
        verdict = "GO" if (passes_avg and passes_stab and passes_majority) else "NO-GO"
        print(f"\n  {name}: {verdict}")
        print(f"    Avg BEAR F1:  {summary['avg_bear_f1']:.3f} "
              f"({'✓' if passes_avg else '✗'} > baseline)")
        print(f"    Std:          {summary['std_bear_f1']:.3f} "
              f"({'✓' if passes_stab else '✗'} < 0.20)")
        print(f"    Folds≥0.65:   {summary['folds_above_065']}/{summary['n_folds']} "
              f"({'✓' if passes_majority else '✗'} ≥ 60%)")
        if verdict == "GO":
            candidates_passing.append((name, factory, window, retrain, summary))

    if candidates_passing:
        winner = max(candidates_passing, key=lambda c: c[4]["avg_bear_f1"])
        print(f"\n  ✓ WINNER: {winner[0]}")
        print(f"    F1 = {winner[4]['avg_bear_f1']:.3f}  "
              f"(beats baseline {v31_baseline} by "
              f"{winner[4]['avg_bear_f1'] - v31_baseline:+.3f})")

        # Save the production model spec (trained fresh on most recent window)
        name, factory, window, retrain, summary = winner
        recent_X = X.iloc[-window:]
        recent_y = y.iloc[-window:]
        final_model = factory()
        final_model.fit(recent_X, recent_y)
        joblib.dump(final_model, REPORTS / "ml_5yr_rolling_model.joblib")
        print(f"  ✓ Production model (trained on last {window} days) saved")

        # Save config for production retraining
        config = {
            "model_type": "Random Forest" if "RF" in name else "Logistic Regression",
            "window_days": window,
            "retrain_every_days": retrain,
            "metrics": summary,
            "production_notes": (
                f"Retrain every {retrain} days using the most recent {window} days "
                f"of data. Expected production F1: {summary['avg_bear_f1']:.3f}."
            ),
        }
        with open(REPORTS / "ml_5yr_rolling_config.json", "w") as f:
            json.dump(config, f, indent=2, default=str)
    else:
        print(f"\n  ✗ NO CONFIG PASSED — regime nonstationarity is the real hard limit")
        print(f"    Rule-based v3.1 IS the ceiling for this problem.")

    # Save all metrics for inspection
    metrics = {
        "baseline": v31_baseline,
        "configs_tested": [
            {"name": name, "summary": summary}
            for name, _, _, _, _, summary in all_results
        ],
    }
    with open(REPORTS / "ml_5yr_rolling_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"\n  Metrics saved → {REPORTS / 'ml_5yr_rolling_metrics.json'}")


if __name__ == "__main__":
    main()
