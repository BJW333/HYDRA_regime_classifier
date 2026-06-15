#!/usr/bin/env python3
"""
FETCH 5 YEARS OF DAILY DATA
============================
Pulls 5 years of daily OHLCV for SOL, ETH, LINK, AVAX, BTC into data/historical_5yr/.

Tries three data sources in order:
  1. yfinance       (Yahoo Finance — simplest, no API key)
  2. CCXT/Binance   (more reliable for crypto)
  3. CryptoCompare  (fallback)

Usage:
  pip install yfinance ccxt requests pandas
  python3 fetch_5yr_data.py

Output: data/historical_5yr/{COIN}_daily.csv with columns:
  date, open, high, low, close, volume
"""
from __future__ import annotations
import sys
import time
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd

OUT_DIR = Path("data/historical_5yr")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SYMBOLS = {
    # symbol → (yfinance_ticker, ccxt_pair, cryptocompare_symbol)
    "BTC": ("BTC-USD",  "BTC/USDT",  "BTC"),
    "ETH": ("ETH-USD",  "ETH/USDT",  "ETH"),
    "SOL": ("SOL-USD",  "SOL/USDT",  "SOL"),
    "LINK": ("LINK-USD", "LINK/USDT", "LINK"),
    "AVAX": ("AVAX-USD", "AVAX/USDT", "AVAX"),
}

YEARS = 5


# =============================================================================
# SOURCE 1: yfinance (simplest)
# =============================================================================

def fetch_yfinance(ticker: str, years: int = YEARS) -> pd.DataFrame:
    """Pull daily OHLCV from Yahoo Finance."""
    try:
        import yfinance as yf
    except ImportError:
        print("  yfinance not installed. Skipping. Install: pip install yfinance")
        return pd.DataFrame()

    end_date = datetime.now()
    start_date = end_date - timedelta(days=years * 365)
    print(f"    yfinance: {ticker} from {start_date.date()} to {end_date.date()}")
    try:
        df = yf.download(ticker, start=start_date, end=end_date, interval="1d",
                          progress=False, auto_adjust=False)
        if df.empty: return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [c.lower() for c in df.columns]
        df.index.name = "date"
        df = df[["open", "high", "low", "close", "volume"]].copy()
        return df
    except Exception as e:
        print(f"      yfinance failed: {e}")
        return pd.DataFrame()


# =============================================================================
# SOURCE 2: CCXT (Binance via ccxt — more reliable for crypto)
# =============================================================================

def fetch_ccxt(pair: str, years: int = YEARS) -> pd.DataFrame:
    """Pull daily OHLCV from Binance via CCXT (handles pagination automatically)."""
    try:
        import ccxt
    except ImportError:
        print("  ccxt not installed. Skipping. Install: pip install ccxt")
        return pd.DataFrame()

    try:
        ex = ccxt.binance()
        ms_per_day = 24 * 60 * 60 * 1000
        end_ts = int(time.time() * 1000)
        start_ts = end_ts - (years * 365 * ms_per_day)
        all_bars = []
        cursor = start_ts
        print(f"    ccxt/binance: {pair} from {datetime.fromtimestamp(start_ts/1000).date()}")
        while cursor < end_ts:
            bars = ex.fetch_ohlcv(pair, timeframe="1d", since=cursor, limit=1000)
            if not bars: break
            all_bars.extend(bars)
            cursor = bars[-1][0] + ms_per_day
            time.sleep(0.3)  # rate limit politely
        if not all_bars: return pd.DataFrame()
        df = pd.DataFrame(all_bars,
                           columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["date"] = pd.to_datetime(df["timestamp"], unit="ms")
        df = df.set_index("date").drop("timestamp", axis=1)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        return df
    except Exception as e:
        print(f"      ccxt failed: {e}")
        return pd.DataFrame()


# =============================================================================
# SOURCE 3: CryptoCompare REST (last resort)
# =============================================================================

def fetch_cryptocompare(symbol: str, years: int = YEARS) -> pd.DataFrame:
    """Pull daily OHLCV from CryptoCompare public API."""
    try:
        import requests
    except ImportError:
        return pd.DataFrame()

    try:
        days_total = years * 365
        all_bars = []
        to_ts = int(time.time())
        while len(all_bars) < days_total:
            chunk_limit = min(2000, days_total - len(all_bars))
            url = (f"https://min-api.cryptocompare.com/data/v2/histoday"
                   f"?fsym={symbol}&tsym=USD&limit={chunk_limit}&toTs={to_ts}")
            r = requests.get(url, timeout=30)
            data = r.json()
            if data.get("Response") != "Success":
                print(f"      cryptocompare error: {data.get('Message')}")
                break
            bars = data["Data"]["Data"]
            all_bars = bars + all_bars
            if len(bars) < chunk_limit: break
            to_ts = bars[0]["time"] - 1
            time.sleep(0.3)
        if not all_bars: return pd.DataFrame()
        df = pd.DataFrame(all_bars)
        df["date"] = pd.to_datetime(df["time"], unit="s")
        df = df.set_index("date").rename(columns={"volumefrom": "volume"})
        df = df[["open", "high", "low", "close", "volume"]].sort_index()
        df = df[~df.index.duplicated(keep="last")]
        return df
    except Exception as e:
        print(f"      cryptocompare failed: {e}")
        return pd.DataFrame()


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print(f"  FETCHING {YEARS} YEARS OF DAILY DATA")
    print("=" * 70)
    print(f"  Symbols: {list(SYMBOLS.keys())}")
    print(f"  Output:  {OUT_DIR}/")
    print()

    summary = []
    for coin, (yf_ticker, ccxt_pair, cc_symbol) in SYMBOLS.items():
        print(f"\n  {coin}:")
        df = pd.DataFrame()

        # Try sources in order
        for src_name, src_fn in [
            ("yfinance", lambda: fetch_yfinance(yf_ticker)),
            ("ccxt",     lambda: fetch_ccxt(ccxt_pair)),
            ("cryptocompare", lambda: fetch_cryptocompare(cc_symbol)),
        ]:
            df = src_fn()
            if not df.empty and len(df) > 100:
                print(f"    ✓ {src_name}: {len(df)} bars  "
                      f"({df.index[0].date()} → {df.index[-1].date()})")
                break

        if df.empty:
            print(f"    ✗ All sources failed for {coin}")
            summary.append((coin, "FAILED", 0, None, None))
            continue

        out_path = OUT_DIR / f"{coin}_USD_daily.csv"
        df.to_csv(out_path)
        summary.append((coin, "OK", len(df), df.index[0].date(), df.index[-1].date()))
        print(f"    Saved → {out_path}")

    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    print(f"  {'Coin':<8} {'Status':<8} {'Bars':>6} {'First':>12} {'Last':>12}")
    print("  " + "─" * 60)
    for coin, status, n, first, last in summary:
        first_s = str(first) if first else "—"
        last_s = str(last) if last else "—"
        print(f"  {coin:<8} {status:<8} {n:>6} {first_s:>12} {last_s:>12}")

    print(f"\n  All data saved to: {OUT_DIR.resolve()}")
    print(f"  Next step: python3 regime_module/scripts/train_ml_5yr.py")


if __name__ == "__main__":
    main()
