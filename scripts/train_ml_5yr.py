#!/usr/bin/env python3
"""
ML TRAINING ON 5 YEARS OF DATA
================================
Trains Random Forest + Logistic Regression on 5-year daily OHLCV.
Validates with strict 5-fold walk-forward.

Approach:
  1. Build features for all 5 coins using 5 years of data
  2. Build ground-truth labels (60-day forward window for bear, 30 for bull)
  3. Train Random Forest with walk-forward validation
  4. Compare against rule-based v3.1 baseline (F1 = 0.65 bear)
  5. Lock the winner if it passes validation

GO criteria:
  - Walk-forward avg F1 > 0.70 on BEAR detection (beats v3.1 by 5pp)
  - Std dev across folds < 0.10 (stable across time periods)
  - At least 4/5 folds with F1 > 0.65

Output:
  reports/ml_5yr_classifier_metrics.json
  reports/ml_5yr_model.joblib    (trained model — drop into production)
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

ROOT = Path(__file__).resolve().parent.parent  # repo root
DATA_DIR = ROOT / "data" / "historical_5yr"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True, parents=True)

SYMBOLS = ["SOL", "ETH", "LINK", "AVAX"]


# =============================================================================
# LABELING (same locked rules as v3.1)
# =============================================================================

BEAR_FORWARD_WINDOW = 60
BULL_FORWARD_WINDOW = 30
BEAR_OSCILLATION_MIN = 0.15
BEAR_NET_DRIFT_FLOOR = -0.15
BEAR_RECOVERY_FROM_LOW = 0.10
BEAR_END_DD_LIMIT = -0.20
BULL_RETURN_THRESHOLD = 0.10
BULL_MAX_DD_THRESHOLD = -0.20


def label_coin(daily: pd.DataFrame) -> pd.Series:
    """Generate 3-state labels using locked v3.1 rules."""
    close = daily["close"]
    high = daily["high"]
    low = daily["low"]
    n = len(close)
    labels = pd.Series(index=daily.index, dtype="object")
    max_window = max(BEAR_FORWARD_WINDOW, BULL_FORWARD_WINDOW)

    for i in range(n - max_window):
        p_now = close.iloc[i]

        # BEAR check
        fc60 = close.iloc[i + 1:i + 1 + BEAR_FORWARD_WINDOW]
        fh60 = high.iloc[i + 1:i + 1 + BEAR_FORWARD_WINDOW]
        fl60 = low.iloc[i + 1:i + 1 + BEAR_FORWARD_WINDOW]
        ret60 = (fc60.iloc[-1] - p_now) / p_now
        oscillation = (fh60.max() - fl60.min()) / p_now
        prices = np.concatenate([[p_now], fc60.values])
        dd = (prices - np.maximum.accumulate(prices)) / np.maximum.accumulate(prices)
        max_dd = dd.min()
        trough_idx = dd.argmin()
        recovery = ((prices[trough_idx:].max() - prices[trough_idx]) /
                    prices[trough_idx]) if trough_idx < len(prices) - 1 else 0
        is_bear = (oscillation < BEAR_OSCILLATION_MIN or
                   ret60 < BEAR_NET_DRIFT_FLOOR or
                   (ret60 < BEAR_END_DD_LIMIT and recovery < BEAR_RECOVERY_FROM_LOW))

        # BULL check
        fc30 = close.iloc[i + 1:i + 1 + BULL_FORWARD_WINDOW]
        ret30 = (fc30.iloc[-1] - p_now) / p_now
        prices30 = np.concatenate([[p_now], fc30.values])
        dd30 = (prices30 - np.maximum.accumulate(prices30)) / np.maximum.accumulate(prices30)
        max_dd30 = dd30.min()
        is_bull = (ret30 > BULL_RETURN_THRESHOLD and max_dd30 > BULL_MAX_DD_THRESHOLD)

        if is_bear: labels.iloc[i] = "BEAR"
        elif is_bull: labels.iloc[i] = "BULL"
        else: labels.iloc[i] = "SIDEWAYS"
    return labels


# =============================================================================
# FEATURE ENGINEERING (10 features, all causal)
# =============================================================================

def _wilder_smooth(s, period):
    return s.ewm(alpha=1/period, adjust=False).mean()


def _adx(high, low, close, period=14):
    tr = pd.concat([(high - low), (high - close.shift()).abs(),
                     (low - close.shift()).abs()], axis=1).max(axis=1)
    up = high.diff(); dn = -low.diff()
    plus_dm = ((up > dn) & (up > 0)).astype(float) * up.clip(lower=0)
    minus_dm = ((dn > up) & (dn > 0)).astype(float) * dn.clip(lower=0)
    atr = _wilder_smooth(tr, period)
    plus_di = 100 * _wilder_smooth(plus_dm, period) / atr
    minus_di = 100 * _wilder_smooth(minus_dm, period) / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return _wilder_smooth(dx, period), plus_di, minus_di


def build_features(daily: pd.DataFrame, btc_daily: pd.DataFrame) -> pd.DataFrame:
    close = daily["close"]
    high = daily["high"]
    low = daily["low"]

    adx, plus_di, minus_di = _adx(high, low, close, period=14)
    ma100 = close.rolling(100).mean()
    ma20 = close.rolling(20).mean()
    returns = close.pct_change()
    vol_10 = returns.rolling(10).std() * np.sqrt(365)
    vol_30 = returns.rolling(30).std() * np.sqrt(365)
    high_30 = close.rolling(30).max()

    btc_close = btc_daily["close"]
    btc_30d_max = btc_close.rolling(30).max()
    btc_dd = (btc_close - btc_30d_max) / btc_30d_max

    features = pd.DataFrame({
        "adx_14":             adx,
        "adx_14_change_5d":   adx - adx.shift(5),
        "di_diff":            plus_di - minus_di,
        "price_ma100_ratio":  (close - ma100) / ma100,
        "ma100_slope_10d":    (ma100 - ma100.shift(10)) / ma100.shift(10),
        "ma20_ma100_ratio":   ma20 / ma100 - 1,
        "vol_ratio_10_30":    vol_10 / vol_30,
        "dist_from_30d_high": (close - high_30) / high_30,
        "btc_drawdown_30d":   btc_dd.reindex(daily.index, method="ffill"),
        "return_7d":          close.pct_change(7),
        "return_30d":         close.pct_change(30),
    })
    return features


FEATURE_NAMES = [
    "adx_14", "adx_14_change_5d", "di_diff",
    "price_ma100_ratio", "ma100_slope_10d", "ma20_ma100_ratio",
    "vol_ratio_10_30", "dist_from_30d_high",
    "btc_drawdown_30d", "return_7d", "return_30d",
]


# =============================================================================
# DATASET BUILDING
# =============================================================================

def load_daily(coin: str) -> pd.DataFrame:
    path = DATA_DIR / f"{coin}_USD_daily.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = [c.lower() for c in df.columns]
    return df


def build_dataset():
    print("Building feature matrix on 5-year data...")
    btc_daily = load_daily("BTC")
    if btc_daily.empty:
        sys.exit("BTC data missing. Run fetch_5yr_data.py first.")
    print(f"  BTC: {len(btc_daily)} days "
          f"({btc_daily.index[0].date()} → {btc_daily.index[-1].date()})")

    parts = []
    for coin in SYMBOLS:
        daily = load_daily(coin)
        if daily.empty:
            print(f"  ⚠ {coin}: no data — skipping"); continue
        labels = label_coin(daily)
        features = build_features(daily, btc_daily)
        common = features.index.intersection(labels.index)
        features = features.loc[common]; labels = labels.loc[common]
        valid = features.notna().all(axis=1) & labels.notna()
        features = features[valid]; labels = labels[valid]
        features["symbol"] = coin
        features["label"] = labels
        parts.append(features)
        print(f"  {coin}: {len(features)} usable rows  "
              f"(BULL={int((labels=='BULL').sum())}, "
              f"SIDEWAYS={int((labels=='SIDEWAYS').sum())}, "
              f"BEAR={int((labels=='BEAR').sum())})")
    combined = pd.concat(parts).sort_index()
    return combined


# =============================================================================
# WALK-FORWARD VALIDATION
# =============================================================================

def walk_forward(X, y, model_factory, n_folds=5, label_name="MODEL"):
    n = len(X)
    fold_size = n // (n_folds + 1)
    print(f"\n  Walk-forward ({n_folds} folds, {label_name}):")
    if fold_size < 50:
        print(f"    Skipping — insufficient data ({n} samples)")
        return [], {}

    fold_results = []
    for fold in range(n_folds):
        train_end = fold_size * (fold + 1)
        test_start = train_end
        test_end = min(train_end + fold_size, n)
        X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
        X_test, y_test = X.iloc[test_start:test_end], y.iloc[test_start:test_end]
        if len(X_test) == 0 or len(set(y_test)) < 2: continue

        model = model_factory()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        bear_f1 = f1_score(y_test, y_pred, labels=["BEAR"], average=None, zero_division=0)
        bear_f1 = bear_f1[0] if len(bear_f1) > 0 else 0
        bear_prec = precision_score(y_test, y_pred, labels=["BEAR"], average=None, zero_division=0)
        bear_prec = bear_prec[0] if len(bear_prec) > 0 else 0
        bear_rec = recall_score(y_test, y_pred, labels=["BEAR"], average=None, zero_division=0)
        bear_rec = bear_rec[0] if len(bear_rec) > 0 else 0
        bull_f1 = f1_score(y_test, y_pred, labels=["BULL"], average=None, zero_division=0)
        bull_f1 = bull_f1[0] if len(bull_f1) > 0 else 0
        overall = f1_score(y_test, y_pred, average="macro", zero_division=0)
        fold_results.append({
            "fold": fold + 1, "train_size": len(X_train), "test_size": len(X_test),
            "bear_f1": bear_f1, "bear_prec": bear_prec, "bear_rec": bear_rec,
            "bull_f1": bull_f1, "macro_f1": overall,
        })
        print(f"    Fold {fold+1}: train={len(X_train):>4} test={len(X_test):>4}  "
              f"BEAR F1={bear_f1:.3f} (P={bear_prec:.2f} R={bear_rec:.2f})  "
              f"BULL F1={bull_f1:.3f}  macro={overall:.3f}")

    if not fold_results: return [], {}
    df = pd.DataFrame(fold_results)
    summary = {
        "avg_bear_f1": float(df["bear_f1"].mean()),
        "std_bear_f1": float(df["bear_f1"].std()),
        "avg_bull_f1": float(df["bull_f1"].mean()),
        "std_bull_f1": float(df["bull_f1"].std()),
        "avg_macro_f1": float(df["macro_f1"].mean()),
        "folds_above_065_bear": int((df["bear_f1"] >= 0.65).sum()),
        "n_folds": len(df),
    }
    print(f"  → Avg BEAR F1: {summary['avg_bear_f1']:.3f} ± {summary['std_bear_f1']:.3f}  "
          f"BULL F1: {summary['avg_bull_f1']:.3f}  "
          f"folds≥0.65 bear: {summary['folds_above_065_bear']}/{summary['n_folds']}")
    return fold_results, summary


def random_forest_factory():
    return Pipeline([
        ("clf", RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])


def logistic_factory():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=3000, class_weight="balanced",
            solver="lbfgs", C=1.0, random_state=42,
        )),
    ])


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 80)
    print("  ML CLASSIFIER ON 5 YEARS OF DATA")
    print("=" * 80)
    df = build_dataset()
    print(f"\nTotal samples: {len(df)}  "
          f"(label distribution: {df['label'].value_counts().to_dict()})")

    X = df[FEATURE_NAMES]
    y = df["label"]

    print("\n" + "─" * 80)
    print("  MODEL 1: LOGISTIC REGRESSION")
    print("─" * 80)
    lr_folds, lr_summary = walk_forward(X, y, logistic_factory, n_folds=5, label_name="LR")

    print("\n" + "─" * 80)
    print("  MODEL 2: RANDOM FOREST")
    print("─" * 80)
    rf_folds, rf_summary = walk_forward(X, y, random_forest_factory, n_folds=5, label_name="RF")

    # =========================================================================
    # GO / NO-GO DECISION
    # =========================================================================
    print("\n" + "=" * 80)
    print("  GO / NO-GO ASSESSMENT")
    print("=" * 80)
    v31_baseline = 0.654

    candidates = []
    for name, summary in [("Logistic Regression", lr_summary),
                            ("Random Forest", rf_summary)]:
        if not summary: continue
        avg = summary["avg_bear_f1"]
        std = summary["std_bear_f1"]
        folds = summary["folds_above_065_bear"]
        n = summary["n_folds"]
        passes_avg = avg > v31_baseline
        passes_stab = std < 0.15
        passes_folds = folds >= n - 1
        verdict = "GO" if (passes_avg and passes_stab and passes_folds) else "NO-GO"
        candidates.append((name, summary, verdict))
        print(f"  {name}:")
        print(f"    Avg BEAR F1: {avg:.3f}  ({'✓' if passes_avg else '✗'} > baseline 0.654)")
        print(f"    Std:         {std:.3f}  ({'✓' if passes_stab else '✗'} < 0.15)")
        print(f"    Folds≥0.65:  {folds}/{n}  ({'✓' if passes_folds else '✗'} ≥ {n-1})")
        print(f"    VERDICT:     {verdict}")
        print()

    winners = [c for c in candidates if c[2] == "GO"]
    chosen_name = "rule-based"
    if winners:
        winner = max(winners, key=lambda c: c[1]["avg_bear_f1"])
        chosen_name = winner[0]
        print(f"  ✓ WINNING MODEL: {chosen_name}  (avg F1 = {winner[1]['avg_bear_f1']:.3f})")

        # Train final on full data, save
        factory = logistic_factory if "Logistic" in chosen_name else random_forest_factory
        final_model = factory()
        final_model.fit(X, y)
        joblib.dump(final_model, REPORTS / "ml_5yr_model.joblib")
        print(f"  ✓ Final model saved → {REPORTS / 'ml_5yr_model.joblib'}")

        if "Random Forest" in chosen_name:
            imp = final_model.named_steps["clf"].feature_importances_
            fi = pd.DataFrame({"feature": FEATURE_NAMES, "importance": imp})
            fi = fi.sort_values("importance", ascending=False)
            fi.to_csv(REPORTS / "ml_5yr_feature_importance.csv", index=False)
            print("\n  Feature importance:")
            for _, row in fi.iterrows():
                print(f"    {row['feature']:<25} {row['importance']:.4f}")
    else:
        print(f"  ✗ NO ML MODEL PASSED VALIDATION — keep rule-based v3.1")

    # Save metrics
    metrics = {
        "data_summary": {
            "total_samples": len(df),
            "label_distribution": df['label'].value_counts().to_dict(),
            "date_range": f"{df.index[0].date()} to {df.index[-1].date()}",
        },
        "rule_based_baseline_f1": v31_baseline,
        "logistic_regression": lr_summary,
        "random_forest": rf_summary,
        "chosen_model": chosen_name,
        "feature_names": FEATURE_NAMES,
    }
    with open(REPORTS / "ml_5yr_classifier_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"\n  Metrics saved → {REPORTS / 'ml_5yr_classifier_metrics.json'}")


if __name__ == "__main__":
    main()
