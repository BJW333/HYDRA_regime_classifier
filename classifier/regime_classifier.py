"""
REGIME CLASSIFIER — pure functions, no trading logic
=====================================================

Two classifiers, designed to layer:

  binary_classifier(...)  → TRADEABLE | UNTRADEABLE
  bull_classifier(...)    → BULL | NOT_BULL

Both consume daily OHLCV and produce per-day labels.

Architecture: indicator-based voting with confirmation + dwell time.

  Binary classifier signals (vote UNTRADEABLE):
    1. ADX(14) > threshold AND -DI > +DI         → -1 vote
    2. price < MA200 AND MA200 falling           → -1 vote
    3. MA50 10-day slope < -slope_threshold      → -1 vote
    4. BTC 30-day drawdown < -threshold          → -1 vote (contagion)

  Bull classifier signals (vote BULL):
    1. ADX(14) > threshold AND +DI > -DI         → +1 vote
    2. price > MA200 * (1+buffer) AND MA200 rising → +1 vote
    3. MA50 10-day slope > +slope_threshold      → +1 vote
    4. Recent N-day return > momentum_threshold  → +1 vote

Voting:
  If vote count >= vote_threshold for confirmation_days consecutive days,
  enter that regime. Stay until contradictory signal sustained for
  confirmation_days, but never switch before dwell_days elapse.

All parameters are inputs — no magic numbers in the logic. Tunable via
grid search.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import pandas as pd


# =============================================================================
# DAILY INDICATOR COMPUTATION
# =============================================================================

def _wilder_smooth(s: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothing = EMA with alpha = 1/period."""
    return s.ewm(alpha=1/period, adjust=False).mean()


def compute_indicators(daily: pd.DataFrame,
                        adx_period: int = 14,
                        ma200_period: int = 200,
                        ma200_slope_lookback: int = 20,
                        ma50_period: int = 50,
                        ma50_slope_lookback: int = 10,
                        momentum_lookback: int = 20,
                        btc_dd_lookback: int = 30,
                        ) -> pd.DataFrame:
    """Compute all indicators we use for voting. Daily-frequency."""
    high  = daily["high"]
    low   = daily["low"]
    close = daily["close"]

    # ADX with +DI/-DI
    tr_components = pd.concat([(high - low),
                                (high - close.shift()).abs(),
                                (low - close.shift()).abs()], axis=1)
    tr = tr_components.max(axis=1)
    atr_smooth = _wilder_smooth(tr, adx_period)

    up = high.diff()
    dn = -low.diff()
    plus_dm  = ((up > dn) & (up > 0)).astype(float) * up.clip(lower=0)
    minus_dm = ((dn > up) & (dn > 0)).astype(float) * dn.clip(lower=0)

    plus_di  = 100 * _wilder_smooth(plus_dm, adx_period)  / atr_smooth
    minus_di = 100 * _wilder_smooth(minus_dm, adx_period) / atr_smooth
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = _wilder_smooth(dx, adx_period)

    # MA200 + slope
    ma200 = close.rolling(ma200_period).mean()
    ma200_slope = (ma200 - ma200.shift(ma200_slope_lookback)) / ma200.shift(ma200_slope_lookback)

    # MA50 + slope
    ma50 = close.rolling(ma50_period).mean()
    ma50_slope = (ma50 - ma50.shift(ma50_slope_lookback)) / ma50.shift(ma50_slope_lookback)

    # Momentum
    momentum = close.pct_change(momentum_lookback)

    # Position relative to MA200 (% above/below)
    ma200_offset = (close - ma200) / ma200

    return pd.DataFrame({
        "close": close,
        "adx": adx,
        "plus_di": plus_di,
        "minus_di": minus_di,
        "ma200": ma200,
        "ma200_slope": ma200_slope,
        "ma200_offset": ma200_offset,
        "ma50": ma50,
        "ma50_slope": ma50_slope,
        "momentum": momentum,
    })


def compute_btc_drawdown(btc_daily: pd.DataFrame,
                          lookback: int = 30) -> pd.Series:
    """30-day rolling drawdown for BTC. Used as contagion vote."""
    close = btc_daily["close"]
    rolling_max = close.rolling(lookback).max()
    return (close - rolling_max) / rolling_max


# =============================================================================
# BINARY CLASSIFIER: TRADEABLE vs UNTRADEABLE
# =============================================================================

@dataclass
class BinaryParams:
    """Tunable parameters for the binary classifier."""
    adx_threshold:           float = 30.0
    ma200_offset_threshold:  float = 0.0      # any below = bearish
    ma200_slope_threshold:   float = 0.0      # any falling = bearish
    ma50_slope_threshold:    float = -0.05    # 5% drop over 10 days
    btc_dd_threshold:        float = -0.25    # 25% BTC drawdown = contagion
    vote_threshold:          int   = 2        # 2 of 4 votes → flip signal
    confirmation_days:       int   = 3
    dwell_days:              int   = 5


def binary_classify(daily: pd.DataFrame,
                     btc_daily: Optional[pd.DataFrame],
                     params: BinaryParams) -> pd.Series:
    """
    Classify each day as TRADEABLE or UNTRADEABLE.

    Returns: pd.Series of labels indexed same as daily.
    """
    ind = compute_indicators(daily)
    btc_dd = compute_btc_drawdown(btc_daily) if btc_daily is not None else None

    # Daily raw votes for UNTRADEABLE
    bearish_votes = pd.Series(0, index=daily.index)

    # Signal 1: ADX trending bearish
    s1 = (ind["adx"] > params.adx_threshold) & (ind["minus_di"] > ind["plus_di"])
    bearish_votes += s1.astype(int)

    # Signal 2: price below 200MA with 200MA falling
    s2 = ((ind["ma200_offset"] < params.ma200_offset_threshold) &
          (ind["ma200_slope"] < params.ma200_slope_threshold))
    bearish_votes += s2.astype(int)

    # Signal 3: 50MA dropping fast
    s3 = ind["ma50_slope"] < params.ma50_slope_threshold
    bearish_votes += s3.astype(int)

    # Signal 4: BTC contagion
    if btc_dd is not None:
        btc_aligned = btc_dd.reindex(daily.index).ffill()
        s4 = btc_aligned < params.btc_dd_threshold
        bearish_votes += s4.astype(int).fillna(0)

    # Raw daily signal
    raw_untradeable = bearish_votes >= params.vote_threshold

    # Apply confirmation + dwell
    return _apply_confirmation_dwell(
        raw_untradeable, "UNTRADEABLE", "TRADEABLE",
        params.confirmation_days, params.dwell_days,
    )


# =============================================================================
# BULL CLASSIFIER: BULL vs NOT_BULL
# =============================================================================

@dataclass
class BullParams:
    """Tunable parameters for the bull classifier."""
    adx_threshold:          float = 30.0
    ma200_offset_threshold: float = 0.05     # 5% above 200MA
    ma200_slope_threshold:  float = 0.0      # any rising = bullish
    ma50_slope_threshold:   float = 0.07     # 7% rise over 10 days
    momentum_threshold:     float = 0.15     # 15% over 20 days
    vote_threshold:         int   = 2
    confirmation_days:      int   = 3
    dwell_days:             int   = 5


def bull_classify(daily: pd.DataFrame, params: BullParams) -> pd.Series:
    """Classify each day as BULL or NOT_BULL."""
    ind = compute_indicators(daily)
    bullish_votes = pd.Series(0, index=daily.index)

    # Signal 1: ADX trending bullish
    s1 = (ind["adx"] > params.adx_threshold) & (ind["plus_di"] > ind["minus_di"])
    bullish_votes += s1.astype(int)

    # Signal 2: price above 200MA by buffer, 200MA rising
    s2 = ((ind["ma200_offset"] > params.ma200_offset_threshold) &
          (ind["ma200_slope"] > params.ma200_slope_threshold))
    bullish_votes += s2.astype(int)

    # Signal 3: 50MA rising fast
    s3 = ind["ma50_slope"] > params.ma50_slope_threshold
    bullish_votes += s3.astype(int)

    # Signal 4: recent momentum positive
    s4 = ind["momentum"] > params.momentum_threshold
    bullish_votes += s4.astype(int)

    raw_bull = bullish_votes >= params.vote_threshold

    return _apply_confirmation_dwell(
        raw_bull, "BULL", "NOT_BULL",
        params.confirmation_days, params.dwell_days,
    )


# =============================================================================
# CONFIRMATION + DWELL LOGIC (shared between both classifiers)
# =============================================================================

def _apply_confirmation_dwell(raw_signal: pd.Series,
                               target_label: str,
                               default_label: str,
                               confirmation_days: int,
                               dwell_days: int) -> pd.Series:
    """
    Take raw daily signals (boolean) and produce confirmed regime labels.

    Logic:
      - Start in default_label state
      - Require `confirmation_days` consecutive raw=True to switch to target
      - Require `confirmation_days` consecutive raw=False to switch back
      - Once switched, must stay in current state for at least `dwell_days`
        before considering another switch
    """
    n = len(raw_signal)
    state = pd.Series(default_label, index=raw_signal.index)
    if n == 0: return state

    raw_array = raw_signal.fillna(False).values
    current_state = default_label
    days_in_state = 0
    confirm_count = 0

    for i in range(n):
        bar_signal = raw_array[i]
        days_in_state += 1

        if current_state == default_label:
            # Looking for target_label confirmation
            if bar_signal:
                confirm_count += 1
                if confirm_count >= confirmation_days and days_in_state >= dwell_days:
                    current_state = target_label
                    days_in_state = 0
                    confirm_count = 0
            else:
                confirm_count = 0
        else:
            # In target state, looking for default_label confirmation
            if not bar_signal:
                confirm_count += 1
                if confirm_count >= confirmation_days and days_in_state >= dwell_days:
                    current_state = default_label
                    days_in_state = 0
                    confirm_count = 0
            else:
                confirm_count = 0

        state.iloc[i] = current_state

    return state


# =============================================================================
# CONVENIENCE: COMBINED CLASSIFIER
# =============================================================================

def combined_classify(daily: pd.DataFrame,
                       btc_daily: Optional[pd.DataFrame],
                       binary_params: BinaryParams,
                       bull_params: BullParams) -> pd.DataFrame:
    """
    Run both classifiers and combine into a single 3-state output.

    Rules:
      UNTRADEABLE always overrides BULL (safety first)

    Output state map:
      UNTRADEABLE          → CASH (grid off)
      TRADEABLE & BULL     → HODL (hold inventory, no grid)
      TRADEABLE & NOT_BULL → GRID (run grid as normal)
    """
    binary  = binary_classify(daily, btc_daily, binary_params)
    bull    = bull_classify(daily, bull_params)

    combined = pd.Series(index=daily.index, dtype="object")
    for i, ts in enumerate(daily.index):
        b = binary.iloc[i]
        bl = bull.iloc[i]
        if b == "UNTRADEABLE":
            combined.iloc[i] = "CASH"
        elif bl == "BULL":
            combined.iloc[i] = "HODL"
        else:
            combined.iloc[i] = "GRID"

    return pd.DataFrame({
        "binary_label": binary,
        "bull_label": bull,
        "combined": combined,
    })
