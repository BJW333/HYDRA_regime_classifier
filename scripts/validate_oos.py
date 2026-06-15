#!/usr/bin/env python3
"""
PROPER OUT-OF-SAMPLE VALIDATION
================================
Time-series cross-validation to test if the 90.6% in-sample number generalizes.

PROTOCOL (strict — no data leakage):
  1. TRAIN cutoff:    2024-01-01
     Daily data, observation scaler, HMM parameters, hyperparameter selection,
     and the BULL anchor all use ONLY pre-2024 data.
  2. TRAINING events: 7 events from 2021-2023. These drive hyperparameter
     selection (vol_window, trend_window, random seed).
  3. TEST events:     5 events from 2024+ that the model has NEVER been
     tuned on. Includes 2 "surprise" events I did not use in any prior
     tuning round (Iran-Israel weekend crash 2024-04-13, yen carry crash
     2024-08-05). These let us see how the model handles events I haven't
     overfit to.
  4. ANCHOR periods:  Moved to pre-2024 (BEAR: Luna 2022, BULL: 2023 H2
     post-banking rally). The original production model used the Trump rally
     as BULL anchor, which would leak 2024+ info into the model.
  5. EVALUATION:      Apply trained model + scaler to full timeline. Compute
     match rates on TEST events. Compare to training match rates to quantify
     overfitting.

OUTPUT:
  - In-sample match rate (training events)
  - Out-of-sample match rate (test events) — THE NUMBER THAT MATTERS
  - Per-coin breakdown
  - Per-event scoring with details
  - Honest overfit measurement (in-sample minus out-of-sample)

USAGE:
  python3 scripts/validate_oos.py
"""
from __future__ import annotations
import json
import sys
import warnings
from pathlib import Path
from itertools import product

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="Model is not converging")
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

try:
    from hmmlearn.hmm import GaussianHMM
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install: pip install hmmlearn scikit-learn")
    sys.exit(1)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "historical_5yr"
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

# =============================================================================
# PROTOCOL CONSTANTS
# =============================================================================

COINS = ["ETH", "SOL", "LINK", "AVAX"]
N_STATES = 3

# The train/test boundary
TRAIN_END = pd.Timestamp("2024-01-01")

# Anchors MUST be entirely pre-TRAIN_END to avoid data leakage
ANCHOR_BEAR_START = pd.Timestamp("2022-05-01")
ANCHOR_BEAR_END   = pd.Timestamp("2022-07-15")
ANCHOR_BULL_START = pd.Timestamp("2023-10-15")   # post-banking-crisis rally
ANCHOR_BULL_END   = pd.Timestamp("2023-12-15")

# TRAINING events — used for hyperparameter selection
# Includes 2 events not in the original event list (Celsius, post-FTX recovery)
# to broaden the training signal
TRAINING_EVENTS = [
    ("2021-11-10", "BTC ATH $69k",        "BULL_OR_SIDEWAYS"),
    ("2022-05-12", "Luna collapse",       "BEAR"),
    ("2022-06-13", "Celsius cascade",     "BEAR"),       # NEW
    ("2022-11-09", "FTX collapse",        "BEAR"),
    ("2023-01-15", "Post-FTX recovery",   "BULL_OR_SIDEWAYS"),  # NEW
    ("2023-03-15", "Banking crisis",      "BEAR"),
    ("2023-10-15", "Spot ETF rumors",     "BULL_OR_SIDEWAYS"),
]

# TEST events — TRUE out-of-sample, never used in any tuning round
# Includes 2 "surprise" events that were NEVER in the original event list:
#   - 2024-04-13: Iran missile attack on Israel weekend → BTC fell ~10%
#   - 2024-08-05: Japanese yen carry trade unwind → BTC fell ~17% in a day
TEST_EVENTS = [
    ("2024-03-14", "BTC ATH $73k",          "BULL_OR_SIDEWAYS"),
    ("2024-04-13", "Iran-Israel attack",    "BEAR"),     # SURPRISE
    ("2024-08-05", "Yen carry crash",       "BEAR"),     # SURPRISE
    ("2024-11-06", "Trump elected",         "BULL"),
    ("2025-01-20", "Trump inauguration",    "BULL"),
]

# Hyperparameter grid
VOL_WINDOWS = [5, 10, 15, 20]
TREND_WINDOWS = [10, 20, 30]
SEEDS = [42, 123, 456, 789, 2026, 31337, 8675309, 271828, 161803, 14142]

MIN_TRANSITIONS = 40
MAX_TRANSITIONS = 250


# =============================================================================
# DATA + FEATURES
# =============================================================================

def load_daily(coin: str) -> pd.DataFrame:
    path = DATA_DIR / f"{coin}_USD_daily.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = [c.lower() for c in df.columns]
    return df


def compute_observations(daily: pd.DataFrame, vol_window: int,
                         trend_window: int) -> pd.DataFrame:
    close = daily["close"]
    log_ret = np.log(close / close.shift(1))
    rolling_vol = log_ret.rolling(vol_window).std()
    trend = log_ret.rolling(trend_window).sum()
    return pd.DataFrame({
        "log_return": log_ret,
        "rolling_vol": rolling_vol,
        "trend": trend,
    }).dropna()


# =============================================================================
# HMM
# =============================================================================

def fit_hmm(obs_scaled_arr: np.ndarray, n_states: int, seed: int):
    try:
        kmeans = KMeans(n_clusters=n_states, n_init=10,
                          random_state=seed).fit(obs_scaled_arr)
        model = GaussianHMM(
            n_components=n_states, covariance_type="full",
            n_iter=500, tol=1e-3, random_state=seed,
            init_params="stc", params="stmc",
        )
        model.means_ = kmeans.cluster_centers_
        model.fit(obs_scaled_arr)
        return model
    except Exception:
        return None


def label_states_anchored(model, obs_scaled: pd.DataFrame):
    """Use pre-2024 anchor periods to identify which state is BEAR vs BULL."""
    hidden = model.predict(obs_scaled.values)
    state_series = pd.Series(hidden, index=obs_scaled.index)

    bear_mask = (state_series.index >= ANCHOR_BEAR_START) & \
                (state_series.index <= ANCHOR_BEAR_END)
    bull_mask = (state_series.index >= ANCHOR_BULL_START) & \
                (state_series.index <= ANCHOR_BULL_END)

    if bear_mask.sum() < 30 or bull_mask.sum() < 30:
        return None  # anchor period not available

    bear_state = state_series[bear_mask].mode().iloc[0]
    bull_state = state_series[bull_mask].mode().iloc[0]

    if bear_state == bull_state:
        return None  # anchor collapsed to one state

    sideways_state = [s for s in range(N_STATES)
                       if s not in (bear_state, bull_state)][0]
    return {int(bear_state): "BEAR",
            int(sideways_state): "SIDEWAYS",
            int(bull_state): "BULL"}


def decode(model, obs_scaled: pd.DataFrame, state_to_label: dict) -> pd.Series:
    hidden = model.predict(obs_scaled.values)
    return pd.Series([state_to_label[int(s)] for s in hidden],
                      index=obs_scaled.index)


def n_transitions(labels: pd.Series) -> int:
    return int((labels != labels.shift()).sum() - 1)


# =============================================================================
# EVENT EVALUATION
# =============================================================================

def event_match(labels: pd.Series, events: list) -> list:
    """For each event: return strict match (exact day) and window match (±7d)."""
    results = []
    for date_str, name, expected in events:
        date = pd.Timestamp(date_str)
        if date < labels.index[0] or date > labels.index[-1]:
            continue

        # Strict: use exact date if available, else closest by |days diff|
        if date in labels.index:
            actual = labels.loc[date]
        else:
            nearby = labels.index[
                (labels.index >= date - pd.Timedelta(days=7)) &
                (labels.index <= date + pd.Timedelta(days=7))]
            if len(nearby) == 0: continue
            closest = nearby[np.argmin(np.abs((nearby - date).days))]
            actual = labels.loc[closest]

        # Window: regimes in ±7d around event
        window_mask = (labels.index >= date - pd.Timedelta(days=7)) & \
                      (labels.index <= date + pd.Timedelta(days=7))
        window_regimes = set(labels[window_mask].unique())

        if expected == "BEAR":
            strict = actual == "BEAR"
            window = "BEAR" in window_regimes
        elif expected == "BULL":
            strict = actual == "BULL"
            window = "BULL" in window_regimes
        elif expected == "BULL_OR_SIDEWAYS":
            strict = actual in ("BULL", "SIDEWAYS")
            window = bool(window_regimes & {"BULL", "SIDEWAYS"})
        else:
            strict = window = True

        results.append({
            "date": date_str, "name": name, "expected": expected,
            "actual": actual, "strict": strict, "window": window,
        })
    return results


def score_results(results: list) -> tuple:
    strict = sum(1 for r in results if r["strict"])
    window = sum(1 for r in results if r["window"])
    total = len(results)
    return strict, window, total


# =============================================================================
# CORE: TRAIN + TEST ONE COIN
# =============================================================================

def validate_coin(coin: str) -> dict:
    print(f"\n{'='*70}")
    print(f"  {coin}")
    print(f"{'='*70}")

    daily_full = load_daily(coin)
    if daily_full.empty:
        print("  ✗ no data"); return None

    daily_train = daily_full[daily_full.index < TRAIN_END]
    print(f"  Train period: {daily_train.index[0].date()} → "
          f"{daily_train.index[-1].date()}  ({len(daily_train)} days)")
    print(f"  Test  period: {TRAIN_END.date()} → "
          f"{daily_full.index[-1].date()}")

    candidates = []
    for vol_w, trend_w in product(VOL_WINDOWS, TREND_WINDOWS):
        # Build training observations
        obs_train = compute_observations(daily_train, vol_w, trend_w)
        if len(obs_train) < 200: continue

        # Fit scaler on TRAINING obs only
        scaler = StandardScaler()
        obs_train_scaled_arr = scaler.fit_transform(obs_train.values)
        obs_train_scaled = pd.DataFrame(obs_train_scaled_arr,
                                          index=obs_train.index,
                                          columns=obs_train.columns)

        for seed in SEEDS:
            model = fit_hmm(obs_train_scaled_arr, N_STATES, seed)
            if model is None: continue

            state_to_label = label_states_anchored(model, obs_train_scaled)
            if state_to_label is None: continue

            train_labels = decode(model, obs_train_scaled, state_to_label)
            n_trans = n_transitions(train_labels)
            if not (MIN_TRANSITIONS <= n_trans <= MAX_TRANSITIONS): continue

            # Score on TRAINING events
            train_results = event_match(train_labels, TRAINING_EVENTS)
            train_strict, train_window, train_total = score_results(train_results)

            candidates.append({
                "vol_window": vol_w, "trend_window": trend_w, "seed": seed,
                "model": model, "scaler": scaler,
                "state_to_label": state_to_label,
                "n_transitions": n_trans,
                "train_strict": train_strict,
                "train_window": train_window,
                "train_total": train_total,
                "train_results": train_results,
                "log_likelihood": float(model.score(obs_train_scaled_arr)),
            })

    if not candidates:
        print("  ✗ No valid candidates"); return None

    # Pick best by training event match; tiebreak by log-likelihood
    best = max(candidates, key=lambda c: (c["train_strict"], c["log_likelihood"]))

    print(f"  ✓ Best config:  vol_window={best['vol_window']}  "
          f"trend_window={best['trend_window']}  seed={best['seed']}")
    print(f"  Stable candidates: {len(candidates)}")
    print(f"  Transitions: {best['n_transitions']}")
    print()
    print(f"  TRAINING events (in-sample, tuned on these):")
    print(f"    Strict: {best['train_strict']}/{best['train_total']}  "
          f"({best['train_strict']/best['train_total']*100:.0f}%)")
    print(f"    Window: {best['train_window']}/{best['train_total']}  "
          f"({best['train_window']/best['train_total']*100:.0f}%)")
    for r in best["train_results"]:
        m = "✓" if r["strict"] else "✗"
        print(f"      {m}  {r['date']}  {r['name']:<22}  "
              f"expected={r['expected']:<18}  actual={r['actual']}")

    # NOW: apply trained model to FULL timeline (using training scaler — no peek)
    # Then evaluate TEST events
    obs_full = compute_observations(daily_full, best['vol_window'],
                                      best['trend_window'])
    obs_full_scaled_arr = best['scaler'].transform(obs_full.values)
    obs_full_scaled = pd.DataFrame(obs_full_scaled_arr,
                                     index=obs_full.index,
                                     columns=obs_full.columns)
    full_labels = decode(best['model'], obs_full_scaled, best['state_to_label'])

    test_results = event_match(full_labels, TEST_EVENTS)
    test_strict, test_window, test_total = score_results(test_results)

    print()
    print(f"  TEST events (OUT-OF-SAMPLE, never used in tuning):")
    print(f"    Strict: {test_strict}/{test_total}  "
          f"({test_strict/test_total*100:.0f}%)")
    print(f"    Window: {test_window}/{test_total}  "
          f"({test_window/test_total*100:.0f}%)")
    for r in test_results:
        m = "✓" if r["strict"] else "✗"
        wm = "✓" if r["window"] else "✗"
        marker = ""
        if "Iran" in r["name"] or "Yen" in r["name"]:
            marker = "  ← SURPRISE event (never in any tuning)"
        print(f"      {m}/{wm}  {r['date']}  {r['name']:<22}  "
              f"expected={r['expected']:<18}  actual={r['actual']}{marker}")

    return {
        "coin": coin,
        "config": {
            "vol_window": best['vol_window'],
            "trend_window": best['trend_window'],
            "seed": best['seed'],
        },
        "train_strict": best['train_strict'],
        "train_window": best['train_window'],
        "train_total": best['train_total'],
        "test_strict": test_strict,
        "test_window": test_window,
        "test_total": test_total,
        "test_results": test_results,
        "train_results": best["train_results"],
        "n_transitions": best['n_transitions'],
    }


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("  PROPER OUT-OF-SAMPLE VALIDATION")
    print("=" * 70)
    print(f"  Train cutoff:    {TRAIN_END.date()}")
    print(f"  Training events: {len(TRAINING_EVENTS)} per coin  (used to tune)")
    print(f"  Test events:     {len(TEST_EVENTS)} per coin  (TRUE held-out)")
    print(f"    - 3 events from original list (Trump elected, etc.) — never seen")
    print(f"    - 2 SURPRISE events never used in ANY tuning round:")
    print(f"        Iran-Israel weekend attack 2024-04-13 (BEAR)")
    print(f"        Yen carry trade unwind 2024-08-05 (BEAR)")
    print()
    print(f"  Anchors (must be pre-2024):")
    print(f"    BEAR: {ANCHOR_BEAR_START.date()} → {ANCHOR_BEAR_END.date()} (Luna)")
    print(f"    BULL: {ANCHOR_BULL_START.date()} → {ANCHOR_BULL_END.date()} (2023 H2 rally)")

    all_results = []
    for coin in COINS:
        r = validate_coin(coin)
        if r is not None:
            all_results.append(r)

    # ─────────────────────────────────────────────────────────────────
    # AGGREGATE SUMMARY
    # ─────────────────────────────────────────────────────────────────
    print()
    print("=" * 70)
    print("  FINAL SCORECARD")
    print("=" * 70)

    # Per-coin
    print(f"\n  {'Coin':<6}  {'Train Strict':<15}  {'Test Strict':<15}  "
          f"{'Test Window':<15}  Overfit")
    print("  " + "─" * 70)
    for r in all_results:
        train_pct = r['train_strict'] / r['train_total'] * 100
        test_pct = r['test_strict'] / r['test_total'] * 100
        test_win_pct = r['test_window'] / r['test_total'] * 100
        overfit = train_pct - test_pct
        print(f"  {r['coin']:<6}  "
              f"{r['train_strict']}/{r['train_total']}  ({train_pct:>3.0f}%)    "
              f"{r['test_strict']}/{r['test_total']}  ({test_pct:>3.0f}%)    "
              f"{r['test_window']}/{r['test_total']}  ({test_win_pct:>3.0f}%)    "
              f"{overfit:+.0f}pp")

    # Total
    train_strict_total = sum(r['train_strict'] for r in all_results)
    train_total_total  = sum(r['train_total']  for r in all_results)
    test_strict_total  = sum(r['test_strict']  for r in all_results)
    test_window_total  = sum(r['test_window']  for r in all_results)
    test_total_total   = sum(r['test_total']   for r in all_results)

    train_pct = train_strict_total / train_total_total * 100
    test_pct  = test_strict_total  / test_total_total * 100
    test_win_pct = test_window_total / test_total_total * 100
    overfit = train_pct - test_pct

    print("  " + "─" * 70)
    print(f"  {'TOTAL':<6}  "
          f"{train_strict_total}/{train_total_total}  ({train_pct:>3.0f}%)   "
          f"{test_strict_total}/{test_total_total}  ({test_pct:>3.0f}%)   "
          f"{test_window_total}/{test_total_total}  ({test_win_pct:>3.0f}%)   "
          f"{overfit:+.0f}pp")

    # ─────────────────────────────────────────────────────────────────
    # SURPRISE-EVENT BREAKOUT
    # ─────────────────────────────────────────────────────────────────
    print()
    print("=" * 70)
    print("  SURPRISE EVENTS (events not used in any prior tuning)")
    print("=" * 70)
    surprise_dates = ["2024-04-13", "2024-08-05"]
    surprise_strict = 0
    surprise_window = 0
    surprise_total = 0
    print(f"  {'Coin':<6}  {'Event':<25}  {'Expected':<10}  {'Actual':<10}  "
          f"{'Strict':<8}  Window")
    print("  " + "─" * 70)
    for r in all_results:
        for ev in r['test_results']:
            if ev['date'] in surprise_dates:
                m  = "✓" if ev["strict"] else "✗"
                wm = "✓" if ev["window"] else "✗"
                print(f"  {r['coin']:<6}  {ev['name']:<25}  "
                      f"{ev['expected']:<10}  {ev['actual']:<10}  "
                      f"{m:<8}  {wm}")
                surprise_strict += int(ev["strict"])
                surprise_window += int(ev["window"])
                surprise_total += 1
    print("  " + "─" * 70)
    if surprise_total:
        print(f"  Surprise events strict: {surprise_strict}/{surprise_total} "
              f"({surprise_strict/surprise_total*100:.0f}%)")
        print(f"  Surprise events window: {surprise_window}/{surprise_total} "
              f"({surprise_window/surprise_total*100:.0f}%)")

    # ─────────────────────────────────────────────────────────────────
    # VERDICT
    # ─────────────────────────────────────────────────────────────────
    print()
    print("=" * 70)
    print("  VERDICT")
    print("=" * 70)
    print(f"  In-sample (training events):       {train_pct:.0f}%")
    print(f"  Out-of-sample STRICT (test events): {test_pct:.0f}%")
    print(f"  Out-of-sample WINDOW (test events): {test_win_pct:.0f}%")
    print(f"  Overfitting magnitude:              {overfit:+.0f}pp")
    print()
    if test_pct >= 75:
        print(f"  ✓ STRONG: out-of-sample holds up well. The 90.6% in-sample is")
        print(f"    not just an artifact of overfitting; the model has real signal.")
    elif test_pct >= 60:
        print(f"  ⚠ MARGINAL: out-of-sample is real but lower than in-sample.")
        print(f"    The model has signal but the 90.6% was inflated by tuning.")
        print(f"    Production performance probably tracks the out-of-sample number.")
    else:
        print(f"  ✗ WEAK: significant overfitting. The 90.6% does not generalize.")
        print(f"    Use the out-of-sample number as the true production estimate.")

    # ─────────────────────────────────────────────────────────────────
    # SAVE RESULTS
    # ─────────────────────────────────────────────────────────────────
    out_path = REPORTS / "oos_validation_report.json"
    serializable = []
    for r in all_results:
        ent = {k: v for k, v in r.items() if k != "model"}
        # convert any non-serializable bits
        serializable.append(ent)
    with open(out_path, "w") as f:
        json.dump({
            "protocol": {
                "train_end": str(TRAIN_END.date()),
                "anchor_bear": [str(ANCHOR_BEAR_START.date()),
                                  str(ANCHOR_BEAR_END.date())],
                "anchor_bull": [str(ANCHOR_BULL_START.date()),
                                  str(ANCHOR_BULL_END.date())],
                "training_events": TRAINING_EVENTS,
                "test_events": TEST_EVENTS,
            },
            "totals": {
                "train_strict_pct": train_pct,
                "test_strict_pct": test_pct,
                "test_window_pct": test_win_pct,
                "overfit_pp": overfit,
            },
            "per_coin": serializable,
        }, f, indent=2, default=str)
    print(f"\n  Report saved: {out_path}")


if __name__ == "__main__":
    main()
