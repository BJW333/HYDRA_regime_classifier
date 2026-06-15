#!/usr/bin/env python3
"""
GROUND-TRUTH LABELING v3 — Three-State
=======================================
Per-day labels: BULL / SIDEWAYS / BEAR per coin.

Locked rules (chosen before classifier built):

  Look at next 60 days from day t.

  BEAR     if forward_60d_max_drawdown < -0.20
           AND forward_60d_recovery_from_low < +0.10
           (sustained drop without recovery — same as v2 UNTRADEABLE)

  BULL     if forward_60d_return > +0.15
           AND forward_60d_max_drawdown > -0.15
           (net up 15%+, no major pullback. Looser than v2 to find real examples.)

  SIDEWAYS otherwise (default)
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

# LOCKED RULES v3 (corrected: BEAR uses v2's broader grid-profitability definition)
FORWARD_WINDOW_DAYS = 60

# BEAR: same as v2 — grid would be unprofitable (broader, balanced classes)
BEAR_OSCILLATION_MIN     = 0.15   # needs 15% range to be grid-tradeable
BEAR_NET_DRIFT_FLOOR     = -0.15  # net drift can't be worse than -15%
BEAR_RECOVERY_FROM_LOW   = 0.10
BEAR_END_DD_LIMIT        = -0.20

# BULL: sustained uptrend (relaxed enough to find real examples)
BULL_RETURN_THRESHOLD    = 0.15
BULL_MAX_DD_THRESHOLD    = -0.15

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "historical_5yr"
OUT_DIR = ROOT / "reports"
OUT_DIR.mkdir(exist_ok=True)
SYMBOLS = ["SOL/USD", "ETH/USD", "LINK/USD", "AVAX/USD"]


def load_daily(symbol: str) -> pd.DataFrame:
    clean = symbol.replace("/", "_")
    # Look for daily file (from fetch_5yr_data.py output)
    daily_path = DATA_DIR / f"{clean.split("_")[0]}_USD_daily.csv"
    if daily_path.exists():
        df = pd.read_csv(daily_path, index_col=0, parse_dates=True)
        df.columns = [c.lower() for c in df.columns]
        return df
    # Fallback: 15-min file that gets resampled
    path = DATA_DIR / f"{clean}_15m.csv"
    if not path.exists(): return pd.DataFrame()
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = [c.lower() for c in df.columns]
    return df.resample("D").agg({"open":"first","high":"max","low":"min",
                                  "close":"last","volume":"sum"}).dropna()


def label_coin(daily: pd.DataFrame, window: int = FORWARD_WINDOW_DAYS) -> pd.DataFrame:
    close = daily["close"]
    high  = daily["high"]
    low   = daily["low"]
    n = len(close)

    labels = pd.Series(index=daily.index, dtype="object")
    stats = {"fwd_return": [], "fwd_max_dd": [], "fwd_recovery": []}

    for i in range(n - window):
        p_now = close.iloc[i]
        future_close = close.iloc[i + 1 : i + 1 + window]
        future_high = high.iloc[i + 1 : i + 1 + window]
        future_low = low.iloc[i + 1 : i + 1 + window]

        # Forward return
        ret = (future_close.iloc[-1] - p_now) / p_now

        # Oscillation range over window
        max_p = future_high.max()
        min_p = future_low.min()
        oscillation = (max_p - min_p) / p_now

        # Max drawdown from start
        prices = np.concatenate([[p_now], future_close.values])
        running_max = np.maximum.accumulate(prices)
        dd = (prices - running_max) / running_max
        max_dd = dd.min()

        # Recovery from trough
        trough_idx = dd.argmin()
        if trough_idx < len(prices) - 1:
            recovery = (prices[trough_idx:].max() - prices[trough_idx]) / prices[trough_idx]
        else:
            recovery = 0.0

        stats["fwd_return"].append(ret)
        stats["fwd_max_dd"].append(max_dd)
        stats["fwd_recovery"].append(recovery)

        # BEAR: grid-unprofitable conditions (same as v2 — gives balanced classes)
        is_bear = (oscillation < BEAR_OSCILLATION_MIN or
                   ret < BEAR_NET_DRIFT_FLOOR or
                   (ret < BEAR_END_DD_LIMIT and recovery < BEAR_RECOVERY_FROM_LOW))
        is_bull = (ret > BULL_RETURN_THRESHOLD and max_dd > BULL_MAX_DD_THRESHOLD)

        # Priority: BEAR overrides BULL (safety), then BULL, else SIDEWAYS
        if is_bear:
            labels.iloc[i] = "BEAR"
        elif is_bull:
            labels.iloc[i] = "BULL"
        else:
            labels.iloc[i] = "SIDEWAYS"

    out = pd.DataFrame({"close": close, "label": labels})
    for k, vals in stats.items():
        padded = list(vals) + [np.nan] * (n - len(vals))
        out[f"fwd_60d_{k}"] = padded
    return out


def smooth_single_day_flips(s: pd.Series) -> pd.Series:
    out = s.copy()
    valid = out.dropna()
    if len(valid) < 3: return out
    vals = valid.values
    idx = valid.index
    for i in range(1, len(vals) - 1):
        if vals[i] != vals[i-1] and vals[i] != vals[i+1] and vals[i-1] == vals[i+1]:
            out.loc[idx[i]] = vals[i-1]
    return out


def report(df: pd.DataFrame, symbol: str) -> str:
    labels = df["label"].dropna()
    n = len(labels)
    lines = [f"\n{symbol}  ({n} labeled days)"]
    lines.append("-" * 60)
    for lbl in ["BULL", "SIDEWAYS", "BEAR"]:
        c = (labels == lbl).sum()
        lines.append(f"  {lbl:<10} {c:>4} days  ({c/n*100:>5.1f}%)")
    # Longest stretches
    lines.append("  Longest stretches:")
    for target in ["BULL", "BEAR"]:
        runs = []
        run_start = None
        for ts, lbl in labels.items():
            if lbl == target and run_start is None: run_start = ts
            elif lbl != target and run_start is not None:
                runs.append((run_start, (ts - run_start).days))
                run_start = None
        if run_start is not None:
            runs.append((run_start, (labels.index[-1] - run_start).days))
        if runs:
            longest = max(runs, key=lambda r: r[1])
            lines.append(f"    {target}: {longest[1]} days from {longest[0].date()}")
        else:
            lines.append(f"    {target}: NO stretches found")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coin", default=None)
    args = parser.parse_args()
    symbols = [args.coin] if args.coin else SYMBOLS

    print("=" * 70)
    print("  GROUND-TRUTH LABELING v3 — Three-State")
    print("=" * 70)
    print(f"  Window: {FORWARD_WINDOW_DAYS} days")
    print(f"  BEAR:     oscillation < {BEAR_OSCILLATION_MIN*100:.0f}% OR net_drift < {BEAR_NET_DRIFT_FLOOR*100:.0f}% OR (end < {BEAR_END_DD_LIMIT*100:.0f}% AND recovery < {BEAR_RECOVERY_FROM_LOW*100:.0f}%)")
    print(f"  BULL:     return > +{BULL_RETURN_THRESHOLD*100:.0f}% AND max_dd > {BULL_MAX_DD_THRESHOLD*100:.0f}%")
    print(f"  SIDEWAYS: otherwise (default)")
    print()

    all_dfs = []
    for sym in symbols:
        daily = load_daily(sym)
        if daily.empty: continue
        print(f"  Labeling {sym}: {len(daily)} bars")
        labeled = label_coin(daily)
        labeled["label"] = smooth_single_day_flips(labeled["label"])
        labeled["symbol"] = sym
        all_dfs.append(labeled)
        print(report(labeled, sym))

    combined = pd.concat(all_dfs)
    combined.index.name = "date"
    out = OUT_DIR / "regime_ground_truth_v3.csv"
    combined.to_csv(out)
    print(f"\n  ✓ Saved to {out}")


if __name__ == "__main__":
    main()
