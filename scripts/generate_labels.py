#!/usr/bin/env python3
"""
GENERATE HMM REGIME LABELS
===========================
Runs the trained HMM classifier on the historical data and saves daily
regime labels per coin to CSV. These label files are then consumed by
HYDRAGRID and HYDRAFLOW backtests without those backtests needing
hmmlearn as a dependency.

USAGE:
    cd regime_classifier/
    python3 scripts/generate_labels.py

OUTPUT:
    data/hmm_labels/ETH_labels.csv
    data/hmm_labels/SOL_labels.csv
    data/hmm_labels/LINK_labels.csv
    data/hmm_labels/AVAX_labels.csv

Each CSV is:
    date,regime
    2021-06-21,SIDEWAYS
    2021-06-22,SIDEWAYS
    ...
"""
from __future__ import annotations
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from classifier.hmm_classifier import HMMRegimeClassifier

DATA_DIR = ROOT / "data" / "historical_5yr"
OUT_DIR = ROOT / "data" / "hmm_labels"
COINS = ["ETH", "SOL", "LINK", "AVAX"]


def main():
    print("=" * 60)
    print("  HMM LABEL GENERATOR")
    print("=" * 60)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # apply_smoothing=False — let HMM's built-in persistence handle stability.
    # Smoothing adds extra confirmation/dwell delay that distorts backtest
    # timing (regime change takes 5+ days to register, hurting OOS realism).
    clf = HMMRegimeClassifier(apply_smoothing=False)

    summary = []
    for coin in COINS:
        path = DATA_DIR / f"{coin}_USD_daily.csv"
        if not path.exists():
            print(f"  ✗ {coin}: data missing at {path}")
            continue

        daily = pd.read_csv(path, index_col=0, parse_dates=True)
        daily.columns = [c.lower() for c in daily.columns]

        try:
            labels = clf.classify_series(coin, daily)
        except FileNotFoundError as e:
            print(f"  ✗ {coin}: {e}")
            continue

        # Save as CSV
        out_path = OUT_DIR / f"{coin}_labels.csv"
        labels.to_csv(out_path, index_label="date", header=["regime"])

        counts = labels.value_counts()
        n = len(labels)
        print(f"  ✓ {coin}: {n} daily labels → {out_path.name}")
        for regime in ["BEAR", "SIDEWAYS", "BULL"]:
            c = int(counts.get(regime, 0))
            pct = c / n * 100 if n else 0
            print(f"      {regime:<8} {c:>4} ({pct:>4.1f}%)")
        summary.append({"coin": coin, "labels": n,
                          "first": str(labels.index[0].date()),
                          "last": str(labels.index[-1].date())})

    print()
    print("  Summary:")
    print(f"  {'Coin':<6} {'Labels':>7}  {'First':<12} {'Last':<12}")
    for s in summary:
        print(f"  {s['coin']:<6} {s['labels']:>7}  {s['first']:<12} {s['last']:<12}")

    print()
    print(f"  All labels saved to: {OUT_DIR}")
    print()
    print(f"  Next steps:")
    print(f"  1. cd ../hydraflow_project/")
    print(f"  2. python3 run_compare.py --labels-dir {OUT_DIR}")
    print(f"  3. For HYDRAGRID: python3 bt_backtest_hmm.py "
            f"--labels-dir {OUT_DIR}")


if __name__ == "__main__":
    main()
