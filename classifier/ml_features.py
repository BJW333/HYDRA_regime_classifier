"""
ML FEATURE ENGINEERING
=======================
Builds the feature matrix for the ML regime classifier.

10 features per day, all CAUSAL (no future leakage):

  1. adx_14                  — current ADX
  2. adx_14_change_5d        — ADX velocity (rising/falling trend strength)
  3. price_ma100_ratio       — price / 100MA - 1
  4. ma100_slope_10d         — 100MA slope over 10 days
  5. ma20_ma100_ratio        — 20MA / 100MA - 1 (cross signal)
  6. vol_ratio_10_30         — 10d realized vol / 30d realized vol
  7. dist_from_30d_high      — (price - 30d high) / 30d high
  8. btc_drawdown_30d        — BTC drawdown over last 30 days (contagion)
  9. return_7d               — trailing 7-day return
  10. return_30d             — trailing 30-day return

All features valid after ~100 days of history (vs ~200 with longer MAs).
This preserves more samples for ML training given our 366-day dataset.

Critical: every feature uses ONLY past data at time t. No look-ahead bias.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Optional


def _wilder_smooth(s: pd.Series, period: int) -> pd.Series:
    return s.ewm(alpha=1/period, adjust=False).mean()


def _compute_adx(high, low, close, period=14):
    """Wilder's ADX. Returns Series indexed same as inputs."""
    tr = pd.concat([(high - low),
                     (high - close.shift()).abs(),
                     (low - close.shift()).abs()], axis=1).max(axis=1)
    up = high.diff()
    dn = -low.diff()
    plus_dm = ((up > dn) & (up > 0)).astype(float) * up.clip(lower=0)
    minus_dm = ((dn > up) & (dn > 0)).astype(float) * dn.clip(lower=0)
    atr_smooth = _wilder_smooth(tr, period)
    plus_di = 100 * _wilder_smooth(plus_dm, period) / atr_smooth
    minus_di = 100 * _wilder_smooth(minus_dm, period) / atr_smooth
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return _wilder_smooth(dx, period)


def build_features(daily: pd.DataFrame, btc_daily: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Construct the 10-feature matrix for one coin."""
    close = daily["close"]
    high  = daily["high"]
    low   = daily["low"]

    features = pd.DataFrame(index=daily.index)

    # 1 & 2: ADX and ADX velocity
    adx = _compute_adx(high, low, close, period=14)
    features["adx_14"] = adx
    features["adx_14_change_5d"] = adx - adx.shift(5)

    # 3 & 4: 100MA position and slope
    ma100 = close.rolling(100).mean()
    features["price_ma100_ratio"] = (close - ma100) / ma100
    features["ma100_slope_10d"] = (ma100 - ma100.shift(10)) / ma100.shift(10)

    # 5: 20MA / 100MA ratio (replaces golden/death cross)
    ma20 = close.rolling(20).mean()
    features["ma20_ma100_ratio"] = ma20 / ma100 - 1

    # 6: Volatility ratio (short-term / medium-term)
    returns = close.pct_change()
    vol_10 = returns.rolling(10).std() * np.sqrt(365)
    vol_30 = returns.rolling(30).std() * np.sqrt(365)
    features["vol_ratio_10_30"] = vol_10 / vol_30

    # 7: Distance from 30-day high
    high_30 = close.rolling(30).max()
    features["dist_from_30d_high"] = (close - high_30) / high_30

    # 8: BTC drawdown over last 30 days
    if btc_daily is not None and not btc_daily.empty:
        btc_close = btc_daily["close"]
        btc_30d_max = btc_close.rolling(30).max()
        btc_dd = (btc_close - btc_30d_max) / btc_30d_max
        features["btc_drawdown_30d"] = btc_dd.reindex(daily.index, method="ffill")
    else:
        features["btc_drawdown_30d"] = 0.0

    # 9 & 10: Trailing returns
    features["return_7d"] = close.pct_change(7)
    features["return_30d"] = close.pct_change(30)

    return features


FEATURE_NAMES = [
    "adx_14",
    "adx_14_change_5d",
    "price_ma100_ratio",
    "ma100_slope_10d",
    "ma20_ma100_ratio",
    "vol_ratio_10_30",
    "dist_from_30d_high",
    "btc_drawdown_30d",
    "return_7d",
    "return_30d",
]
