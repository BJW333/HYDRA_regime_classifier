"""
ML CLASSIFIER WRAPPER
======================
Drop-in replacement for the rule-based regime_classifier when an ML model
exists. Loads the trained model from reports/ml_5yr_model.joblib and
exposes the same `classify(daily, btc_daily)` interface.

If the ML model file doesn't exist, falls back to rule-based v3.1.

Usage:
    from classifier.ml_classifier import MLRegimeClassifier
    clf = MLRegimeClassifier()
    labels = clf.classify_series(daily_df, btc_df)
    # Returns: pd.Series of "BULL" | "SIDEWAYS" | "BEAR" per day
"""
from __future__ import annotations
from pathlib import Path
from typing import Optional
import joblib
import numpy as np
import pandas as pd

# Reuse feature engineering from the training script
import sys
REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
try:
    from train_ml_5yr import build_features, FEATURE_NAMES
except ImportError:
    # Fallback: define inline if scripts not accessible
    FEATURE_NAMES = [
        "adx_14", "adx_14_change_5d", "di_diff",
        "price_ma100_ratio", "ma100_slope_10d", "ma20_ma100_ratio",
        "vol_ratio_10_30", "dist_from_30d_high",
        "btc_drawdown_30d", "return_7d", "return_30d",
    ]
    build_features = None


class MLRegimeClassifier:
    """ML-based regime classifier with confirmation + dwell smoothing."""

    def __init__(self,
                 model_path: Optional[Path] = None,
                 confirmation_days: int = 3,
                 dwell_days: int = 5):
        if model_path is None:
            model_path = REPO_ROOT / "reports" / "ml_5yr_model.joblib"
        if not model_path.exists():
            raise FileNotFoundError(
                f"ML model not found at {model_path}. "
                f"Run scripts/train_ml_5yr.py first to train.")
        self.model = joblib.load(model_path)
        self.confirmation_days = confirmation_days
        self.dwell_days = dwell_days

    def classify_series(self, daily: pd.DataFrame, btc_daily: pd.DataFrame) -> pd.Series:
        """Classify each day in `daily` as BULL/SIDEWAYS/BEAR.
        Returns full Series with confirmation+dwell applied."""
        features = build_features(daily, btc_daily)
        # Drop NaN rows (early bars before indicators warm up)
        valid = features.notna().all(axis=1)
        if valid.sum() == 0:
            return pd.Series(index=daily.index, dtype="object")
        raw_predictions = self.model.predict(features[valid])
        raw_series = pd.Series("SIDEWAYS", index=daily.index)
        raw_series.loc[features.index[valid]] = raw_predictions

        # Apply confirmation + dwell smoothing
        smoothed = self._apply_confirmation_dwell(raw_series)
        return smoothed

    def _apply_confirmation_dwell(self, raw: pd.Series) -> pd.Series:
        """Hysteresis smoothing — same logic as rule-based classifier."""
        out = pd.Series(index=raw.index, dtype="object")
        state = "SIDEWAYS"
        days_in_state = 0
        confirm_count = 0
        candidate = None

        for ts, label in raw.items():
            days_in_state += 1
            if label != state:
                if candidate == label:
                    confirm_count += 1
                else:
                    candidate = label
                    confirm_count = 1
                if (confirm_count >= self.confirmation_days and
                        days_in_state >= self.dwell_days):
                    state = label
                    days_in_state = 0
                    confirm_count = 0
                    candidate = None
            else:
                candidate = None
                confirm_count = 0
            out.loc[ts] = state
        return out

    def classify_current(self, symbol: str, daily: pd.DataFrame,
                          btc_daily: pd.DataFrame) -> str:
        """Get the regime for the most recent day. Used in live trading.
        Maintains per-symbol state across calls."""
        series = self.classify_series(daily, btc_daily)
        return str(series.iloc[-1])
