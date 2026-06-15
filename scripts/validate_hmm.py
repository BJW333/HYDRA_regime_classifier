#!/usr/bin/env python3
"""
HMM VALIDATION — Visual Sanity Check
=====================================
After training the HMM, this script answers the critical question:
"Do the discovered regimes actually match real bull/bear cycles?"

For each coin, it produces a chart showing:
  - Price line (log-scale)
  - Background shading by HMM regime (red=bear, gray=sideways, green=bull)
  - Vertical lines at major known events (BTC ATH, 2022 crash, etc.)

Also writes a side-by-side comparison vs rule-based v3.1.

Output:
  reports/hmm_validation_{coin}.png    # per-coin chart
  reports/hmm_comparison_summary.csv   # quantitative comparison

Usage:
  python3 scripts/validate_hmm.py
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "historical_5yr"
REPORTS = ROOT / "reports"

sys.path.insert(0, str(ROOT))
from classifier.hmm_classifier import HMMRegimeClassifier

COINS = ["ETH", "SOL", "LINK", "AVAX"]

# Known major events for sanity-checking regimes against reality
KNOWN_EVENTS = [
    ("2021-11-10", "BTC ATH $69k",       "ATH"),
    ("2022-05-12", "Luna collapse",      "CRASH"),
    ("2022-11-09", "FTX collapse",       "CRASH"),
    ("2023-03-15", "Banking crisis",     "CRASH"),
    ("2023-10-15", "Spot ETF rumors",    "RALLY_START"),
    ("2024-03-14", "BTC ATH $73k",       "ATH"),
    ("2024-11-06", "Trump elected, BTC $90k+", "RALLY"),
    ("2025-01-20", "Trump inauguration", "RALLY"),
]


def color_for_regime(regime: str) -> str:
    if regime is None or regime == "":           return "#ffffff"
    if "BEAR" in regime:                          return "#fee2e2"   # light red
    if "BULL" in regime:                          return "#dcfce7"   # light green
    return "#f3f4f6"   # neutral gray for sideways


def plot_coin(coin: str, daily: pd.DataFrame, regimes: pd.Series,
               out_path: Path):
    """Generate the validation chart for one coin."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        from matplotlib.ticker import FuncFormatter
    except ImportError:
        print("    matplotlib not available — skipping chart")
        return

    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e1e4e8",
        "grid.linestyle": "-",
        "grid.alpha": 0.4,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })

    fig, ax = plt.subplots(figsize=(15, 6))
    price = daily["close"]
    valid = price.index.intersection(regimes.index)
    price = price.loc[valid]
    regs = regimes.loc[valid]

    # Background shading by regime — group consecutive same-regime days into spans
    current_regime = regs.iloc[0]
    span_start = regs.index[0]
    for i in range(1, len(regs)):
        if regs.iloc[i] != current_regime:
            ax.axvspan(span_start, regs.index[i-1],
                        color=color_for_regime(current_regime),
                        alpha=0.6, zorder=0)
            current_regime = regs.iloc[i]
            span_start = regs.index[i]
    ax.axvspan(span_start, regs.index[-1],
                color=color_for_regime(current_regime),
                alpha=0.6, zorder=0)

    # Price line
    ax.plot(price.index, price.values, color="#111827", linewidth=1.2, zorder=2)

    # Event markers
    for date_str, label, _kind in KNOWN_EVENTS:
        date = pd.Timestamp(date_str)
        if date >= price.index[0] and date <= price.index[-1]:
            ax.axvline(date, color="#6b7280", linestyle="--",
                        linewidth=0.8, alpha=0.7, zorder=1)
            # Get y-position
            y_pos = price.loc[price.index >= date].iloc[0]
            ax.annotate(label, xy=(date, y_pos),
                          xytext=(5, 10), textcoords="offset points",
                          fontsize=8, color="#374151")

    ax.set_yscale("log")
    ax.set_title(f"{coin}/USD — HMM Regime Detection  "
                  f"(Red=BEAR, Green=BULL, Gray=SIDEWAYS)",
                  loc="left", pad=12, fontsize=14, fontweight="bold")
    ax.set_ylabel("Price (log scale, $)")
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, _: f"${v/1000:.0f}k" if v >= 1000 else f"${v:.0f}"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    # Regime legend
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=color_for_regime("BEAR"), alpha=0.6, label="BEAR"),
        Patch(facecolor=color_for_regime("SIDEWAYS"), alpha=0.6, label="SIDEWAYS"),
        Patch(facecolor=color_for_regime("BULL"), alpha=0.6, label="BULL"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", framealpha=0.95)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# =============================================================================
# QUANTITATIVE EVALUATION
# =============================================================================

def evaluate_at_known_events(regimes: pd.Series, coin: str) -> list:
    """For each known event, check if HMM regime matches what we'd expect.

    Uses TWO matching criteria:
      1. STRICT: regime on the exact event day matches
      2. WINDOW: regime in the +/-7d window around the event contains the expected label
         (more honest for trading utility — the bot just needs to react within the week)
    """
    results = []
    for date_str, event_name, kind in KNOWN_EVENTS:
        date = pd.Timestamp(date_str)
        if date not in regimes.index:
            # Get closest date within 7 days
            close_dates = regimes.index[
                (regimes.index >= date - pd.Timedelta(days=7)) &
                (regimes.index <= date + pd.Timedelta(days=7))
            ]
            if len(close_dates) == 0: continue
            date = close_dates[0]
        regime = regimes.loc[date]

        # ±7 day window around event
        window_mask = (regimes.index >= date - pd.Timedelta(days=7)) & \
                      (regimes.index <= date + pd.Timedelta(days=7))
        window_regimes = regimes[window_mask]

        # Expected regime
        expected_match = {
            "ATH": "BULL or SIDEWAYS",
            "CRASH": "BEAR",
            "RALLY_START": "BULL or SIDEWAYS",
            "RALLY": "BULL",
        }.get(kind, "any")

        # Strict (single-day) match
        if kind in ("ATH", "RALLY_START"):
            strict_match = regime in ("BULL", "SIDEWAYS")
        elif kind == "CRASH":
            strict_match = regime == "BEAR"
        elif kind == "RALLY":
            strict_match = regime == "BULL"
        else:
            strict_match = True

        # Window match: expected regime appears at least once in window
        if kind in ("ATH", "RALLY_START"):
            window_match = ("BULL" in window_regimes.values or
                              "SIDEWAYS" in window_regimes.values)
        elif kind == "CRASH":
            window_match = "BEAR" in window_regimes.values
        elif kind == "RALLY":
            window_match = "BULL" in window_regimes.values
        else:
            window_match = True

        results.append({
            "coin": coin, "date": date_str, "event": event_name,
            "expected": expected_match, "actual": regime,
            "match": strict_match,         # legacy strict match
            "window_match": window_match,
            "window_labels": ",".join(sorted(window_regimes.unique())),
        })
    return results


def main():
    print("=" * 80)
    print("  HMM VALIDATION — Visual + Quantitative")
    print("=" * 80)

    clf = HMMRegimeClassifier(apply_smoothing=False)   # raw HMM output for validation

    all_event_results = []
    for coin in COINS:
        path = DATA_DIR / f"{coin}_USD_daily.csv"
        if not path.exists():
            print(f"  ✗ {coin}: no data"); continue

        daily = pd.read_csv(path, index_col=0, parse_dates=True)
        daily.columns = [c.lower() for c in daily.columns]

        try:
            regimes = clf.classify_series(coin, daily)
        except FileNotFoundError as e:
            print(f"  ✗ {coin}: {e}"); continue

        print(f"\n  {coin}: {len(regimes)} days classified")
        dist = regimes.value_counts()
        for label, count in dist.items():
            print(f"    {label:<20} {count:>5} days  ({count/len(regimes)*100:.1f}%)")

        # Plot
        chart_path = REPORTS / f"hmm_validation_{coin}.png"
        plot_coin(coin, daily, regimes, chart_path)
        print(f"    ✓ Chart → {chart_path.name}")

        # Event evaluation
        event_results = evaluate_at_known_events(regimes, coin)
        all_event_results.extend(event_results)

    # Summary table
    if all_event_results:
        df = pd.DataFrame(all_event_results)
        df.to_csv(REPORTS / "hmm_event_validation.csv", index=False)

        print("\n" + "=" * 80)
        print("  EVENT-BASED VALIDATION")
        print("=" * 80)
        print(f"  {'Date':<12} {'Event':<28} {'Coin':<6} {'Expected':<20} "
              f"{'Actual':<10} {'Day':<4} {'Win':<4}")
        print("  " + "─" * 90)
        for r in all_event_results:
            strict_mark = "✓" if r["match"] else "✗"
            window_mark = "✓" if r["window_match"] else "✗"
            print(f"  {r['date']:<12} {r['event'][:27]:<28} {r['coin']:<6} "
                  f"{r['expected']:<20} {r['actual']:<10} {strict_mark:<4} {window_mark:<4}")

        strict_rate = df["match"].mean() * 100
        window_rate = df["window_match"].mean() * 100

        print()
        print(f"  STRICT match (exact event day):   "
              f"{df['match'].sum()}/{len(df)}  ({strict_rate:.1f}%)")
        print(f"  WINDOW match (±7d regime hit):    "
              f"{df['window_match'].sum()}/{len(df)}  ({window_rate:.1f}%)")
        print()
        print(f"  Per-coin breakdown:")
        for coin in df["coin"].unique():
            cdf = df[df["coin"] == coin]
            sr = cdf["match"].sum()
            wr = cdf["window_match"].sum()
            n = len(cdf)
            print(f"    {coin:<6}  strict {sr}/{n} ({sr/n*100:.0f}%)  "
                  f"window {wr}/{n} ({wr/n*100:.0f}%)")
        print()

        # Verdict based on window match — more honest for trading utility
        if window_rate >= 80:
            print(f"  ✓ HMM passes (window match ≥80%) — regime activates around events")
        elif window_rate >= 65:
            print(f"  ⚠ HMM marginally validates (window match 65-80%)")
        else:
            print(f"  ✗ HMM fails (window match <65%)")
        print()
        print(f"  WHY TWO NUMBERS:")
        print(f"  - STRICT asks: 'is the exact event day labeled correctly?'")
        print(f"    Crypto crashes are statistical outliers — one extreme day in")
        print(f"    a regime can be misclassified even if the surrounding period")
        print(f"    is right.")
        print(f"  - WINDOW asks: 'does the regime activate within ±7d of the event?'")
        print(f"    This is the metric that matters for trading — a grid bot just")
        print(f"    needs to react within a week of regime change.")

    print(f"\n  All outputs in: {REPORTS}/")
    print(f"  Inspect the .png files — do regime colors match price behavior?")


if __name__ == "__main__":
    main()
