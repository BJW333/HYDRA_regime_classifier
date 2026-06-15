#!/usr/bin/env python3
"""
LABELING v3.1 — More inclusive BULL detection
==============================================
v3 used 60-day window with +15%/-15% requirement → only ETH qualified.
v3.1 uses:
  - 30-day forward window for BULL (crypto bulls move fast)
  - +10% return with max -20% drawdown (much looser)
  - Same BEAR rules as v3 (proven to work)
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

# LOCKED RULES v3.1
BEAR_FORWARD_WINDOW = 60   # bears are slower
BULL_FORWARD_WINDOW = 30   # bulls are faster

# BEAR: same as v3 (grid-unprofitable conditions)
BEAR_OSCILLATION_MIN    = 0.15
BEAR_NET_DRIFT_FLOOR    = -0.15
BEAR_RECOVERY_FROM_LOW  = 0.10
BEAR_END_DD_LIMIT       = -0.20

# BULL: relaxed (catch more pump periods)
BULL_RETURN_THRESHOLD   = 0.10    # was 0.15 in v3 → 0.10 in v3.1
BULL_MAX_DD_THRESHOLD   = -0.20   # was -0.15 in v3 → -0.20 in v3.1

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


def label_coin(daily: pd.DataFrame) -> pd.DataFrame:
    close = daily["close"]
    high  = daily["high"]
    low   = daily["low"]
    n = len(close)

    labels = pd.Series(index=daily.index, dtype="object")
    max_window = max(BEAR_FORWARD_WINDOW, BULL_FORWARD_WINDOW)

    for i in range(n - max_window):
        p_now = close.iloc[i]

        # BEAR check (60-day forward window)
        future_close_60 = close.iloc[i + 1 : i + 1 + BEAR_FORWARD_WINDOW]
        future_high_60 = high.iloc[i + 1 : i + 1 + BEAR_FORWARD_WINDOW]
        future_low_60 = low.iloc[i + 1 : i + 1 + BEAR_FORWARD_WINDOW]
        ret_60 = (future_close_60.iloc[-1] - p_now) / p_now
        max_p_60 = future_high_60.max()
        min_p_60 = future_low_60.min()
        oscillation_60 = (max_p_60 - min_p_60) / p_now
        prices_60 = np.concatenate([[p_now], future_close_60.values])
        dd_60 = (prices_60 - np.maximum.accumulate(prices_60)) / np.maximum.accumulate(prices_60)
        max_dd_60 = dd_60.min()
        trough_idx_60 = dd_60.argmin()
        recovery_60 = ((prices_60[trough_idx_60:].max() - prices_60[trough_idx_60]) /
                        prices_60[trough_idx_60]) if trough_idx_60 < len(prices_60)-1 else 0
        is_bear = (oscillation_60 < BEAR_OSCILLATION_MIN or
                   ret_60 < BEAR_NET_DRIFT_FLOOR or
                   (ret_60 < BEAR_END_DD_LIMIT and recovery_60 < BEAR_RECOVERY_FROM_LOW))

        # BULL check (30-day forward window, looser)
        future_close_30 = close.iloc[i + 1 : i + 1 + BULL_FORWARD_WINDOW]
        ret_30 = (future_close_30.iloc[-1] - p_now) / p_now
        prices_30 = np.concatenate([[p_now], future_close_30.values])
        dd_30 = (prices_30 - np.maximum.accumulate(prices_30)) / np.maximum.accumulate(prices_30)
        max_dd_30 = dd_30.min()
        is_bull = (ret_30 > BULL_RETURN_THRESHOLD and max_dd_30 > BULL_MAX_DD_THRESHOLD)

        # Priority: BEAR > BULL > SIDEWAYS
        if is_bear:
            labels.iloc[i] = "BEAR"
        elif is_bull:
            labels.iloc[i] = "BULL"
        else:
            labels.iloc[i] = "SIDEWAYS"

    return pd.DataFrame({"close": close, "label": labels})


def smooth_flips(s: pd.Series) -> pd.Series:
    out = s.copy()
    valid = out.dropna()
    if len(valid) < 3: return out
    vals = valid.values
    idx = valid.index
    for i in range(1, len(vals) - 1):
        if vals[i] != vals[i-1] and vals[i] != vals[i+1] and vals[i-1] == vals[i+1]:
            out.loc[idx[i]] = vals[i-1]
    return out


def main():
    print("=" * 70)
    print("  LABELING v3.1 — Relaxed BULL detection")
    print("=" * 70)
    print(f"  BEAR window: {BEAR_FORWARD_WINDOW}d (unchanged from v3)")
    print(f"  BULL window: {BULL_FORWARD_WINDOW}d (was 60d in v3)")
    print(f"  BULL: return > +{BULL_RETURN_THRESHOLD*100:.0f}% AND max_dd > {BULL_MAX_DD_THRESHOLD*100:.0f}%")
    print(f"  (v3 was +15%/-15% — only ETH qualified. v3.1 is +10%/-20% — looser.)")
    print()

    all_dfs = []
    for sym in SYMBOLS:
        daily = load_daily(sym)
        if daily.empty: continue
        labeled = label_coin(daily)
        labeled["label"] = smooth_flips(labeled["label"])
        labeled["symbol"] = sym
        all_dfs.append(labeled)
        valid = labeled["label"].dropna()
        bull_n = (valid == "BULL").sum()
        bear_n = (valid == "BEAR").sum()
        side_n = (valid == "SIDEWAYS").sum()
        n = len(valid)
        print(f"  {sym}: BULL={bull_n}({bull_n/n*100:.0f}%)  "
              f"SIDEWAYS={side_n}({side_n/n*100:.0f}%)  "
              f"BEAR={bear_n}({bear_n/n*100:.0f}%)")

    combined = pd.concat(all_dfs)
    combined.index.name = "date"
    out = OUT_DIR / "regime_ground_truth_v31.csv"
    combined.to_csv(out)
    print(f"\n  ✓ Saved to {out}")


if __name__ == "__main__":
    main()
