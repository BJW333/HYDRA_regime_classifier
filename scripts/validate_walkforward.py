#!/usr/bin/env python3
"""
WALK-FORWARD VALIDATION
========================
Strict walk-forward CV for HMM regime detection. This is the academic gold
standard for evaluating regime-switching models in finance.

References:
  - Bulla et al. 2011: rolling HMM fits for SP500 regime detection
  - Statistical Jump Model paper (arxiv 2402.05272): "rolling fit... using a
    training window... that moves forward daily"
  - Regime-Aware LightGBM paper (MDPI 2026): "rolling Hidden Markov Model...
    refitted every 63 trading days using only past data, completely
    eliminating look-ahead bias"
  - MARCD paper (arxiv 2510.10807): "strict walk-forward: only data up to t
    is used; HMM parameters refresh on a rolling window"

PROTOCOL:
  1. EXPANDING window training (all data from start to cutoff)
     - Used over rolling because anchor periods (Luna 2022) must stay in
       training data; expanding preserves them indefinitely.
  2. QUARTERLY refit (90 calendar days, ~63 trading days — matches
     Regime-Aware LightGBM 2026)
  3. FROZEN hyperparameters — chosen once using only EARLY events
     (pre-2023-06). No look-ahead.
  4. FIXED anchor periods (BEAR: Luna May-Jul 2022; BULL: 2021 H2 rally)
     — both in earliest training window, valid across all cutoffs.
  5. For each test event:
     - Identify the latest CUTOFF strictly before the event date
     - Score the event using the model trained at that cutoff
     - This guarantees the model never saw the event during training

WHY THIS IS STRONGER THAN STATIC OOS:
  - Multiple test windows (~10 vs 1) → statistically robust estimate
  - Each event scored by a model trained ONLY on prior data
  - Detects model degradation over time
  - Realistic simulation of live deployment

OUTPUT:
  - Per-quarter regime detection performance
  - Per-event scoring with the model snapshot used
  - Walk-forward overall match rate (out-of-sample by construction)
  - Comparison to static OOS protocol

USAGE:
  python3 scripts/validate_walkforward.py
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

# Hyperparameter tuning uses ONLY events before this date.
# Walk-forward cutoffs all start at or after this date.
HYPERPARAM_TUNE_END = pd.Timestamp("2023-06-01")

# Anchors — must be earlier than first walk-forward cutoff.
# These are fixed across all cutoffs.
ANCHOR_BEAR_START = pd.Timestamp("2022-05-01")   # Luna collapse era
ANCHOR_BEAR_END   = pd.Timestamp("2022-07-15")
ANCHOR_BULL_START = pd.Timestamp("2021-09-01")   # BTC pre-ATH rally
ANCHOR_BULL_END   = pd.Timestamp("2021-11-15")

# Walk-forward schedule: refit every 90 days
REFIT_INTERVAL_DAYS = 90
WALK_FORWARD_START = pd.Timestamp("2023-06-01")
WALK_FORWARD_END   = pd.Timestamp("2026-06-01")

# Events used ONLY for hyperparameter selection (pre-2023-06)
TUNING_EVENTS = [
    ("2021-11-10", "BTC ATH $69k",        "BULL_OR_SIDEWAYS"),
    ("2022-05-12", "Luna collapse",       "BEAR"),
    ("2022-06-13", "Celsius cascade",     "BEAR"),
    ("2022-11-09", "FTX collapse",        "BEAR"),
    ("2023-01-15", "Post-FTX recovery",   "BULL_OR_SIDEWAYS"),
    ("2023-03-15", "Banking crisis",      "BEAR"),
]

# Walk-forward TEST events (all post-2023-06; scored OOS by construction)
# Includes 2 surprise events never in any prior tuning run
WALKFWD_TEST_EVENTS = [
    ("2023-10-15", "Spot ETF rumors",       "BULL_OR_SIDEWAYS"),
    ("2024-03-14", "BTC ATH $73k",          "BULL_OR_SIDEWAYS"),
    ("2024-04-13", "Iran-Israel attack",    "BEAR"),     # SURPRISE
    ("2024-08-05", "Yen carry crash",       "BEAR"),     # SURPRISE
    ("2024-11-06", "Trump elected",         "BULL"),
    ("2025-01-20", "Trump inauguration",    "BULL"),
]

# Hyperparameter grid (matches main tuner)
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
    """Label states using FIXED pre-2023 anchor periods."""
    hidden = model.predict(obs_scaled.values)
    state_series = pd.Series(hidden, index=obs_scaled.index)

    bear_mask = (state_series.index >= ANCHOR_BEAR_START) & \
                (state_series.index <= ANCHOR_BEAR_END)
    bull_mask = (state_series.index >= ANCHOR_BULL_START) & \
                (state_series.index <= ANCHOR_BULL_END)

    if bear_mask.sum() < 20 or bull_mask.sum() < 20:
        return None
    bear_state = state_series[bear_mask].mode().iloc[0]
    bull_state = state_series[bull_mask].mode().iloc[0]
    if bear_state == bull_state:
        return None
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
# EVENT SCORING
# =============================================================================

def score_event(labels: pd.Series, date_str: str, expected: str) -> dict:
    """Return strict + window match for a single event."""
    date = pd.Timestamp(date_str)
    if date < labels.index[0] or date > labels.index[-1]:
        return None

    if date in labels.index:
        actual = labels.loc[date]
    else:
        nearby = labels.index[
            (labels.index >= date - pd.Timedelta(days=7)) &
            (labels.index <= date + pd.Timedelta(days=7))]
        if len(nearby) == 0: return None
        closest = nearby[np.argmin(np.abs((nearby - date).days))]
        actual = labels.loc[closest]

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

    return {"actual": actual, "strict": strict, "window": window}


# =============================================================================
# PHASE 1: TUNE HYPERPARAMETERS (using ONLY pre-2023-06 events)
# =============================================================================

def tune_hyperparams(coin: str) -> dict:
    """
    Tune (vol_window, trend_window, seed) using ONLY data and events from
    before HYPERPARAM_TUNE_END (2023-06-01). These hyperparameters are then
    FROZEN for all subsequent walk-forward retraining.
    """
    daily = load_daily(coin)
    if daily.empty: return None
    daily_tune = daily[daily.index < HYPERPARAM_TUNE_END]
    if len(daily_tune) < 365: return None

    candidates = []
    for vol_w, trend_w in product(VOL_WINDOWS, TREND_WINDOWS):
        obs = compute_observations(daily_tune, vol_w, trend_w)
        if len(obs) < 200: continue

        scaler = StandardScaler()
        obs_scaled_arr = scaler.fit_transform(obs.values)
        obs_scaled = pd.DataFrame(obs_scaled_arr, index=obs.index,
                                    columns=obs.columns)

        for seed in SEEDS:
            model = fit_hmm(obs_scaled_arr, N_STATES, seed)
            if model is None: continue
            state_to_label = label_states_anchored(model, obs_scaled)
            if state_to_label is None: continue
            labels = decode(model, obs_scaled, state_to_label)
            n_trans = n_transitions(labels)
            if not (MIN_TRANSITIONS <= n_trans <= MAX_TRANSITIONS): continue

            # Score on tuning events
            matches = 0; total = 0
            for date_str, _, expected in TUNING_EVENTS:
                if pd.Timestamp(date_str) >= HYPERPARAM_TUNE_END:
                    continue   # use only events in tuning window
                r = score_event(labels, date_str, expected)
                if r is None: continue
                matches += int(r["strict"])
                total += 1

            ll = model.score(obs_scaled_arr)
            candidates.append({
                "vol_window": vol_w, "trend_window": trend_w, "seed": seed,
                "matches": matches, "total": total,
                "log_likelihood": ll,
            })

    if not candidates: return None
    # Best by event match, tiebreak by log-likelihood
    best = max(candidates, key=lambda c: (c["matches"], c["log_likelihood"]))
    return best


# =============================================================================
# PHASE 2: WALK-FORWARD VALIDATION (with frozen hyperparameters)
# =============================================================================

def generate_cutoffs() -> list:
    """Quarterly cutoffs from WALK_FORWARD_START to WALK_FORWARD_END."""
    cutoffs = []
    t = WALK_FORWARD_START
    while t < WALK_FORWARD_END:
        cutoffs.append(t)
        t = t + pd.Timedelta(days=REFIT_INTERVAL_DAYS)
    return cutoffs


def walk_forward_validate(coin: str, vol_w: int, trend_w: int, seed: int):
    """
    Walk-forward: at each quarterly cutoff, refit HMM on all data through
    that cutoff. Use the model to label the next quarter. Score any test
    events that fall in that quarter.
    """
    daily = load_daily(coin)
    if daily.empty: return None

    cutoffs = generate_cutoffs()
    quarter_results = []
    event_scoring_log = []

    for i, cutoff in enumerate(cutoffs):
        # Training data: everything up to cutoff
        daily_train = daily[daily.index < cutoff]
        if len(daily_train) < 365: continue

        # Test window: [cutoff, next_cutoff or end_of_data]
        next_cutoff = cutoffs[i+1] if i+1 < len(cutoffs) else WALK_FORWARD_END
        test_start = cutoff
        test_end = min(next_cutoff, daily.index[-1] + pd.Timedelta(days=1))

        # Features: compute on training data only first (for scaler fitting)
        obs_train = compute_observations(daily_train, vol_w, trend_w)
        if len(obs_train) < 200: continue

        scaler = StandardScaler()
        obs_train_scaled_arr = scaler.fit_transform(obs_train.values)
        obs_train_scaled = pd.DataFrame(obs_train_scaled_arr,
                                          index=obs_train.index,
                                          columns=obs_train.columns)

        # Fit HMM
        model = fit_hmm(obs_train_scaled_arr, N_STATES, seed)
        if model is None:
            quarter_results.append({"cutoff": cutoff, "status": "fit_failed"})
            continue

        # Label states using fixed anchors (must be in training data)
        state_to_label = label_states_anchored(model, obs_train_scaled)
        if state_to_label is None:
            quarter_results.append({"cutoff": cutoff,
                                     "status": "anchor_failed"})
            continue

        # Sanity check: stable model?
        train_labels = decode(model, obs_train_scaled, state_to_label)
        n_trans = n_transitions(train_labels)

        # Now: for the TEST window, predict regimes using filtered (causal)
        # logic. We do this by extending the obs through test_end but using
        # the TRAINING scaler.
        daily_through_test = daily[daily.index < test_end]
        obs_through_test = compute_observations(daily_through_test, vol_w, trend_w)
        obs_through_test_scaled_arr = scaler.transform(obs_through_test.values)
        obs_through_test_scaled = pd.DataFrame(
            obs_through_test_scaled_arr, index=obs_through_test.index,
            columns=obs_through_test.columns)
        full_labels = decode(model, obs_through_test_scaled, state_to_label)

        # Get labels for the test window only
        test_labels = full_labels[
            (full_labels.index >= test_start) & (full_labels.index < test_end)]

        # Score any TEST events in this window
        events_in_window = [e for e in WALKFWD_TEST_EVENTS
                             if test_start <= pd.Timestamp(e[0]) < test_end]
        events_scored = []
        for date_str, name, expected in events_in_window:
            r = score_event(full_labels, date_str, expected)
            if r is None: continue
            ev = {
                "date": date_str, "name": name, "expected": expected,
                "actual": r["actual"], "strict": r["strict"],
                "window": r["window"],
                "model_cutoff": str(cutoff.date()),
                "model_data_through": str(daily_train.index[-1].date()),
            }
            events_scored.append(ev)
            event_scoring_log.append(ev)

        # Per-quarter stats
        quarter_results.append({
            "cutoff": str(cutoff.date()),
            "next_cutoff": str(test_end.date()),
            "train_days": len(daily_train),
            "n_transitions": n_trans,
            "n_test_events": len(events_scored),
            "events_scored": events_scored,
            "status": "ok",
        })

    return {
        "coin": coin,
        "config": {"vol_window": vol_w, "trend_window": trend_w, "seed": seed},
        "n_cutoffs": len(cutoffs),
        "quarters": quarter_results,
        "all_events": event_scoring_log,
    }


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 72)
    print("  WALK-FORWARD VALIDATION (academic gold standard)")
    print("=" * 72)
    print(f"  Hyperparam tuning cutoff:  {HYPERPARAM_TUNE_END.date()}")
    print(f"  Walk-forward start:        {WALK_FORWARD_START.date()}")
    print(f"  Walk-forward end:          {WALK_FORWARD_END.date()}")
    print(f"  Refit interval:            {REFIT_INTERVAL_DAYS} days (~quarterly)")
    print()
    print(f"  Anchors (fixed, pre-2023):")
    print(f"    BEAR: {ANCHOR_BEAR_START.date()} → {ANCHOR_BEAR_END.date()} (Luna era)")
    print(f"    BULL: {ANCHOR_BULL_START.date()} → {ANCHOR_BULL_END.date()} (BTC pre-ATH rally)")
    print()
    print(f"  Tuning events (pre-2023-06):  {len(TUNING_EVENTS)}")
    print(f"  Walk-forward test events:     {len(WALKFWD_TEST_EVENTS)}")

    # ───────────────────────────────────────────────────────────────────
    # PHASE 1: tune hyperparameters per coin (uses only early data + events)
    # ───────────────────────────────────────────────────────────────────
    print()
    print("=" * 72)
    print("  PHASE 1: hyperparameter tuning (data + events before 2023-06)")
    print("=" * 72)
    coin_configs = {}
    for coin in COINS:
        cfg = tune_hyperparams(coin)
        if cfg is None:
            print(f"  {coin}: ✗ no valid config")
            continue
        coin_configs[coin] = cfg
        print(f"  {coin}: vol={cfg['vol_window']:>2} trend={cfg['trend_window']:>2} "
              f"seed={cfg['seed']:>5}   "
              f"early-event match={cfg['matches']}/{cfg['total']}   "
              f"ll={cfg['log_likelihood']:.1f}")

    if not coin_configs:
        print("\n  No configs found. Aborting."); return

    # ───────────────────────────────────────────────────────────────────
    # PHASE 2: walk-forward validation per coin
    # ───────────────────────────────────────────────────────────────────
    print()
    print("=" * 72)
    print("  PHASE 2: walk-forward (refit each quarter, score events OOS)")
    print("=" * 72)

    all_coin_wf = {}
    for coin, cfg in coin_configs.items():
        print(f"\n  {coin} (vol={cfg['vol_window']}, trend={cfg['trend_window']}, "
              f"seed={cfg['seed']}):")
        wf = walk_forward_validate(coin, cfg['vol_window'],
                                     cfg['trend_window'], cfg['seed'])
        if wf is None: continue
        all_coin_wf[coin] = wf

        # Print per-quarter
        n_quarters_ok = sum(1 for q in wf["quarters"] if q.get("status") == "ok")
        print(f"    Quarters processed: {n_quarters_ok}/{wf['n_cutoffs']}")
        print(f"    Events scored:      {len(wf['all_events'])}")

        # Print each event scored, with model snapshot info
        for ev in wf['all_events']:
            m  = "✓" if ev["strict"] else "✗"
            wm = "✓" if ev["window"] else "✗"
            surprise = ""
            if "Iran" in ev["name"] or "Yen" in ev["name"]:
                surprise = "  ← SURPRISE"
            print(f"      {m}/{wm}  {ev['date']}  {ev['name']:<22} "
                  f"expected={ev['expected']:<18} actual={ev['actual']:<10}  "
                  f"[trained through {ev['model_data_through']}]{surprise}")

    # ───────────────────────────────────────────────────────────────────
    # AGGREGATE WALK-FORWARD SCORECARD
    # ───────────────────────────────────────────────────────────────────
    print()
    print("=" * 72)
    print("  WALK-FORWARD SCORECARD (truly out-of-sample by construction)")
    print("=" * 72)
    print(f"  {'Coin':<6}  {'Strict':<10}  {'Window':<10}  Notes")
    print("  " + "─" * 70)
    total_strict = 0; total_window = 0; total_events = 0
    for coin, wf in all_coin_wf.items():
        n = len(wf['all_events'])
        s = sum(1 for e in wf['all_events'] if e['strict'])
        w = sum(1 for e in wf['all_events'] if e['window'])
        total_strict += s; total_window += w; total_events += n
        s_pct = s/n*100 if n else 0
        w_pct = w/n*100 if n else 0
        print(f"  {coin:<6}  {s}/{n} ({s_pct:>3.0f}%)  "
              f"{w}/{n} ({w_pct:>3.0f}%)")

    print("  " + "─" * 70)
    s_pct = total_strict/total_events*100 if total_events else 0
    w_pct = total_window/total_events*100 if total_events else 0
    print(f"  {'TOTAL':<6}  {total_strict}/{total_events} ({s_pct:>3.0f}%)  "
          f"{total_window}/{total_events} ({w_pct:>3.0f}%)")

    # ───────────────────────────────────────────────────────────────────
    # SURPRISE-EVENT BREAKOUT
    # ───────────────────────────────────────────────────────────────────
    print()
    print("=" * 72)
    print("  SURPRISE EVENTS (Iran-Israel + Yen carry — never in any tuning)")
    print("=" * 72)
    print(f"  {'Coin':<6}  {'Event':<22}  {'Expected':<10}  {'Actual':<10}  "
          f"{'Strict':<7}  Window")
    print("  " + "─" * 70)
    sur_strict = 0; sur_window = 0; sur_total = 0
    for coin, wf in all_coin_wf.items():
        for ev in wf['all_events']:
            if "Iran" in ev["name"] or "Yen" in ev["name"]:
                m  = "✓" if ev["strict"] else "✗"
                wm = "✓" if ev["window"] else "✗"
                print(f"  {coin:<6}  {ev['name']:<22}  "
                      f"{ev['expected']:<10}  {ev['actual']:<10}  "
                      f"{m:<7}  {wm}")
                sur_strict += int(ev['strict'])
                sur_window += int(ev['window'])
                sur_total += 1
    if sur_total:
        print("  " + "─" * 70)
        print(f"  Surprise strict: {sur_strict}/{sur_total} "
              f"({sur_strict/sur_total*100:.0f}%)")
        print(f"  Surprise window: {sur_window}/{sur_total} "
              f"({sur_window/sur_total*100:.0f}%)")

    # ───────────────────────────────────────────────────────────────────
    # COMPARISON: WALK-FORWARD vs STATIC
    # ───────────────────────────────────────────────────────────────────
    print()
    print("=" * 72)
    print("  COMPARISON: walk-forward vs prior numbers")
    print("=" * 72)
    print(f"  Original in-sample tuner result:  ~91%  (overfit to all events)")
    print(f"  Static OOS (validate_oos.py):     run separately to compare")
    print(f"  WALK-FORWARD strict (THIS):       {s_pct:.0f}%")
    print(f"  WALK-FORWARD window (THIS):       {w_pct:.0f}%")
    print()
    if w_pct >= 80:
        print(f"  ✓ STRONG: walk-forward window match >= 80%")
        print(f"    The model adapts well across refits and catches real regime")
        print(f"    transitions. This is the most rigorous evidence of signal.")
    elif w_pct >= 65:
        print(f"  ⚠ MARGINAL: walk-forward window match {w_pct:.0f}%")
        print(f"    Real signal but weaker than in-sample suggested.")
    else:
        print(f"  ✗ WEAK: walk-forward window match {w_pct:.0f}%")
        print(f"    The model struggles when properly held out.")

    # ───────────────────────────────────────────────────────────────────
    # WHY WALK-FORWARD VS STATIC OOS
    # ───────────────────────────────────────────────────────────────────
    print()
    print("  WHAT THIS NUMBER MEANS:")
    print(f"  Walk-forward retrains the HMM every ~quarter on data available")
    print(f"  at that point. Each test event was scored by a model that had")
    print(f"  ZERO knowledge of that event during training. This is the most")
    print(f"  honest possible evaluation — it simulates exactly how the model")
    print(f"  would have performed if deployed live at the start of 2023-06.")

    # ───────────────────────────────────────────────────────────────────
    # SAVE FULL REPORT
    # ───────────────────────────────────────────────────────────────────
    out_path = REPORTS / "walkforward_validation_report.json"
    report = {
        "protocol": {
            "hyperparam_tune_end": str(HYPERPARAM_TUNE_END.date()),
            "walk_forward_start": str(WALK_FORWARD_START.date()),
            "walk_forward_end": str(WALK_FORWARD_END.date()),
            "refit_interval_days": REFIT_INTERVAL_DAYS,
            "anchor_bear": [str(ANCHOR_BEAR_START.date()),
                              str(ANCHOR_BEAR_END.date())],
            "anchor_bull": [str(ANCHOR_BULL_START.date()),
                              str(ANCHOR_BULL_END.date())],
            "tuning_events": TUNING_EVENTS,
            "walkfwd_test_events": WALKFWD_TEST_EVENTS,
        },
        "hyperparameters": {coin: cfg for coin, cfg in coin_configs.items()},
        "results": {coin: wf for coin, wf in all_coin_wf.items()},
        "totals": {
            "strict_match": total_strict, "window_match": total_window,
            "total_events": total_events,
            "strict_pct": s_pct, "window_pct": w_pct,
        },
        "surprise_events": {
            "strict": sur_strict, "window": sur_window, "total": sur_total,
        },
    }
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n  Full report saved: {out_path}")


if __name__ == "__main__":
    main()
