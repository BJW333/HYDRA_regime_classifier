#!/usr/bin/env python3
"""
ML REGIME CLASSIFIER — Rigorous Walk-Forward Validation
========================================================
Trains Logistic Regression and Random Forest on engineered features.
Validates with 5-fold walk-forward (NOT random splits).

Output classes:
  BEAR     (mapped from v3 ground truth)
  SIDEWAYS
  BULL

The rule-based classifier hit F1 = 0.65 on BEAR detection.
GO criteria for ML:
  - Walk-forward F1 > 0.65 on at least 4 of 5 folds (matches rule-based)
  - Stretch: walk-forward F1 > 0.70 average
NO-GO:
  - Walk-forward F1 < 0.60 average  → reject, keep rule-based
  - Std dev across folds > 0.15      → unstable, reject

Outputs:
  reports/ml_feature_importance.csv
  reports/ml_walkforward_results.csv
  reports/ml_classifier_metrics.json
  reports/ml_model.joblib  (saved scikit-learn pipeline)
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
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "classifier"))
from ml_features import build_features, FEATURE_NAMES
sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_regimes_v3 import load_daily, SYMBOLS

REPORTS = Path(__file__).resolve().parent.parent / "reports"
REPORTS.mkdir(exist_ok=True)


# =============================================================================
# DATA PREPARATION
# =============================================================================

def build_dataset():
    """
    Build the unified ML dataset: features X, labels y, indexed by (symbol, date).
    Combines all 4 coins into one big training set.
    """
    print("Building feature matrix for all coins...")

    # Load ground-truth labels
    gt = pd.read_csv(REPORTS / "regime_ground_truth_v3.csv",
                     index_col="date", parse_dates=True)
    labels_by_coin = {sym: gt[gt["symbol"] == sym].copy() for sym in gt["symbol"].unique()}

    btc_daily = load_daily("BTC/USD")

    parts = []
    for sym in SYMBOLS:
        daily = load_daily(sym)
        if daily.empty:
            continue
        features = build_features(daily, btc_daily)
        labels = labels_by_coin[sym]["label"]
        # Align indices
        common = features.index.intersection(labels.index)
        features = features.loc[common]
        labels = labels.loc[common]
        # Drop rows with any NaN feature (early period before all indicators compute)
        valid_mask = features.notna().all(axis=1) & labels.notna()
        features = features[valid_mask]
        labels = labels[valid_mask]
        features["symbol"] = sym
        features["label"] = labels
        parts.append(features)
        print(f"  {sym}: {len(features)} usable samples  "
              f"(labels: {labels.value_counts().to_dict()})")

    combined = pd.concat(parts)
    return combined


# =============================================================================
# WALK-FORWARD VALIDATION
# =============================================================================

def walk_forward_validate(X, y, model_factory, n_folds=5, label="MODEL"):
    """
    Walk-forward validation: train on first N folds, test on N+1.

    Returns dict with per-fold metrics and aggregates.
    """
    # Sort by date — critical for walk-forward
    n = len(X)
    fold_size = n // (n_folds + 1)  # +1 because first fold is just training

    fold_metrics = []
    print(f"\n  Walk-forward validation ({n_folds} folds, {label}):")

    for fold in range(n_folds):
        train_end = fold_size * (fold + 1)
        test_start = train_end
        test_end = min(train_end + fold_size, n)

        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]
        X_test = X.iloc[test_start:test_end]
        y_test = y.iloc[test_start:test_end]

        if len(X_test) == 0 or len(set(y_test)) < 2:
            print(f"    Fold {fold+1}: SKIPPED (no test data or single class)")
            continue

        model = model_factory()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Per-class F1
        bear_f1 = f1_score(y_test, y_pred, labels=["BEAR"], average=None, zero_division=0)
        bear_f1 = bear_f1[0] if len(bear_f1) > 0 else 0
        bear_prec = precision_score(y_test, y_pred, labels=["BEAR"], average=None, zero_division=0)
        bear_prec = bear_prec[0] if len(bear_prec) > 0 else 0
        bear_rec = recall_score(y_test, y_pred, labels=["BEAR"], average=None, zero_division=0)
        bear_rec = bear_rec[0] if len(bear_rec) > 0 else 0

        # Overall (macro)
        overall_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

        fold_metrics.append({
            "fold": fold + 1,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "bear_f1": bear_f1,
            "bear_precision": bear_prec,
            "bear_recall": bear_rec,
            "overall_macro_f1": overall_f1,
        })
        print(f"    Fold {fold+1}: train={len(X_train):>4} test={len(X_test):>4}  "
              f"BEAR F1={bear_f1:.3f} (P={bear_prec:.2f} R={bear_rec:.2f})  "
              f"overall F1={overall_f1:.3f}")

    df = pd.DataFrame(fold_metrics)
    if df.empty:
        return df, {"avg_bear_f1": 0, "std_bear_f1": 0, "folds_above_065": 0}

    avg_bear_f1 = df["bear_f1"].mean()
    std_bear_f1 = df["bear_f1"].std()
    folds_above = int((df["bear_f1"] >= 0.65).sum())
    print(f"  → Avg BEAR F1: {avg_bear_f1:.3f}  std: {std_bear_f1:.3f}  "
          f"folds ≥0.65: {folds_above}/{len(df)}")

    return df, {
        "avg_bear_f1": avg_bear_f1,
        "std_bear_f1": std_bear_f1,
        "folds_above_065": folds_above,
        "n_folds": len(df),
    }


# =============================================================================
# MODEL FACTORIES
# =============================================================================

def logistic_factory():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="lbfgs",
            C=1.0,
            random_state=42,
        )),
    ])


def random_forest_factory():
    return Pipeline([
        # No scaling needed for tree-based models
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_depth=6,             # shallow trees to avoid overfit
            min_samples_leaf=10,     # require multiple samples per leaf
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 80)
    print("  ML REGIME CLASSIFIER — WALK-FORWARD VALIDATION")
    print("=" * 80)

    df = build_dataset()
    print(f"\nTotal samples: {len(df)}")
    print(f"Label distribution: {df['label'].value_counts().to_dict()}")
    print()

    # Sort by date for walk-forward — critical
    df = df.sort_index()

    X = df[FEATURE_NAMES]
    y = df["label"]

    # =========================================================================
    # MODEL 1: Logistic Regression (simplest baseline)
    # =========================================================================
    print("\n" + "─" * 80)
    print("  MODEL 1: LOGISTIC REGRESSION (multinomial)")
    print("─" * 80)
    lr_folds, lr_summary = walk_forward_validate(
        X, y, logistic_factory, n_folds=5, label="Logistic Regression")

    # =========================================================================
    # MODEL 2: Random Forest (handles nonlinearity)
    # =========================================================================
    print("\n" + "─" * 80)
    print("  MODEL 2: RANDOM FOREST (shallow, regularized)")
    print("─" * 80)
    rf_folds, rf_summary = walk_forward_validate(
        X, y, random_forest_factory, n_folds=5, label="Random Forest")

    # =========================================================================
    # COMPARISON
    # =========================================================================
    print("\n" + "=" * 80)
    print("  RESULTS COMPARISON")
    print("=" * 80)

    rule_based_baseline = 0.654   # v3 BEAR F1 on test set

    print(f"\n  {'Method':<35} {'Avg BEAR F1':>12} {'Std':>8} {'Folds≥0.65':>11}")
    print("  " + "─" * 70)
    print(f"  {'Rule-based (v3 baseline)':<35} {rule_based_baseline:>12.3f} "
          f"{'   N/A':>8} {'   N/A':>11}")
    print(f"  {'Logistic Regression':<35} {lr_summary['avg_bear_f1']:>12.3f} "
          f"{lr_summary['std_bear_f1']:>8.3f} "
          f"{lr_summary['folds_above_065']}/{lr_summary['n_folds']:>{6}}")
    print(f"  {'Random Forest':<35} {rf_summary['avg_bear_f1']:>12.3f} "
          f"{rf_summary['std_bear_f1']:>8.3f} "
          f"{rf_summary['folds_above_065']}/{rf_summary['n_folds']:>{6}}")

    # =========================================================================
    # GO / NO-GO DECISION
    # =========================================================================
    print("\n" + "=" * 80)
    print("  GO / NO-GO DECISION")
    print("=" * 80)

    candidates = []
    for name, summary in [("Logistic Regression", lr_summary),
                            ("Random Forest", rf_summary)]:
        avg = summary["avg_bear_f1"]
        std = summary["std_bear_f1"]
        folds = summary["folds_above_065"]
        n = summary["n_folds"]
        passes_avg   = avg > rule_based_baseline
        passes_folds = folds >= n - 1     # at least N-1 folds at or above baseline
        passes_std   = std < 0.15
        verdict = "GO" if (passes_avg and passes_folds and passes_std) else "NO-GO"
        reasons = []
        if not passes_avg: reasons.append(f"avg F1 {avg:.3f} ≤ baseline {rule_based_baseline:.3f}")
        if not passes_folds: reasons.append(f"only {folds}/{n} folds ≥ 0.65")
        if not passes_std: reasons.append(f"std {std:.3f} > 0.15 (unstable)")
        candidates.append((name, summary, verdict, reasons))
        print(f"  {name}: {verdict}")
        if reasons:
            for r in reasons:
                print(f"    - {r}")

    # Pick winner if any
    winners = [c for c in candidates if c[2] == "GO"]
    if winners:
        winner = max(winners, key=lambda c: c[1]["avg_bear_f1"])
        print(f"\n  ✓ WINNING MODEL: {winner[0]}  "
              f"(avg F1 = {winner[1]['avg_bear_f1']:.3f})")
        chosen_name = winner[0]
        chosen_factory = (logistic_factory if "Logistic" in chosen_name
                          else random_forest_factory)

        # Train final model on ALL data and save
        final = chosen_factory()
        final.fit(X, y)
        joblib.dump(final, REPORTS / "ml_model.joblib")
        print(f"  ✓ Final model trained on full dataset, saved to ml_model.joblib")

        # Feature importance (Random Forest only)
        if "Random Forest" in chosen_name:
            importances = final.named_steps["clf"].feature_importances_
            fi = pd.DataFrame({
                "feature": FEATURE_NAMES,
                "importance": importances,
            }).sort_values("importance", ascending=False)
            fi.to_csv(REPORTS / "ml_feature_importance.csv", index=False)
            print(f"\n  Feature importance (top 10):")
            for _, row in fi.iterrows():
                print(f"    {row['feature']:<25} {row['importance']:.4f}")

    else:
        print(f"\n  ✗ NO MODEL PASSED — keeping rule-based classifier")
        chosen_name = "rule-based"

    # =========================================================================
    # SAVE OUTPUTS
    # =========================================================================
    lr_folds.to_csv(REPORTS / "ml_walkforward_lr.csv", index=False)
    rf_folds.to_csv(REPORTS / "ml_walkforward_rf.csv", index=False)

    metrics = {
        "rule_based_baseline_test_f1": rule_based_baseline,
        "logistic_regression": lr_summary,
        "random_forest": rf_summary,
        "chosen_model": chosen_name,
        "n_total_samples": len(df),
        "label_distribution": df["label"].value_counts().to_dict(),
        "feature_names": FEATURE_NAMES,
    }
    with open(REPORTS / "ml_classifier_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Metrics saved to {REPORTS / 'ml_classifier_metrics.json'}")


if __name__ == "__main__":
    main()
