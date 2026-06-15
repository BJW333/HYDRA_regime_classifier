"""
HMM CLASSIFIER — PRODUCTION WRAPPER
====================================
Loads trained HMM models (one per coin) and provides a clean classify()
interface matching the rule-based regime_classifier.py.

Usage:
    from classifier.hmm_classifier import HMMRegimeClassifier

    clf = HMMRegimeClassifier()       # auto-loads all coin models from reports/
    labels = clf.classify_series("SOL", sol_daily_df)
    # Returns pd.Series of BEAR / SIDEWAYS / BULL labels per day

    # For live trading:
    current_regime = clf.classify_current("SOL", sol_daily_df)
    # Returns "BEAR" | "SIDEWAYS" | "BULL"

Key design: each coin gets its own HMM model. Different coins have
different volatility regimes and the literature (Koki et al. 2022)
confirms per-coin training outperforms pooled training.
"""
from __future__ import annotations
from pathlib import Path
from typing import Optional
import joblib
import numpy as np
import pandas as pd


class HMMRegimeClassifier:
    """HMM-based regime classifier with optional confirmation/dwell smoothing."""

    def __init__(self,
                 models_dir: Optional[Path] = None,
                 confirmation_days: int = 3,
                 dwell_days: int = 5,
                 apply_smoothing: bool = True):
        """
        Args:
          models_dir: Directory containing hmm_{COIN}_model.joblib files.
                      Defaults to ../reports/ relative to this file.
          confirmation_days: New regime must persist this many days to confirm.
          dwell_days: Once in a regime, stay at least this long before switching.
          apply_smoothing: Apply confirmation+dwell smoothing on top of raw HMM
                           output. Mostly redundant since HMM already has
                           regime persistence built-in, but useful for ultra-stable.
        """
        if models_dir is None:
            models_dir = Path(__file__).resolve().parent.parent / "reports"
        self.models_dir = Path(models_dir)
        self.confirmation_days = confirmation_days
        self.dwell_days = dwell_days
        self.apply_smoothing = apply_smoothing
        self._models = {}   # coin → {model, state_to_label, n_states, feature_names}

    def _load_model(self, coin: str) -> dict:
        """Lazy-load a coin's HMM model. Cached after first load."""
        if coin in self._models:
            return self._models[coin]
        path = self.models_dir / f"hmm_{coin}_model.joblib"
        if not path.exists():
            raise FileNotFoundError(
                f"HMM model not found for {coin} at {path}. "
                f"Run scripts/train_hmm.py first.")
        self._models[coin] = joblib.load(path)
        return self._models[coin]

    def _compute_observations(self, daily: pd.DataFrame,
                                vol_window: int = 10,
                                trend_window: int = 20) -> pd.DataFrame:
        """Feature pipeline: returns + vol + trend.

        Defaults are placeholders; the actual coin-specific windows are
        loaded from the model bundle in classify_series().
        """
        close = daily["close"]
        log_ret = np.log(close / close.shift(1))
        rolling_vol = log_ret.rolling(vol_window).std()
        trend = log_ret.rolling(trend_window).sum()
        return pd.DataFrame({
            "log_return": log_ret,
            "rolling_vol": rolling_vol,
            "trend_20d": trend,
        }).dropna()

    def classify_series(self, coin: str, daily: pd.DataFrame) -> pd.Series:
        """
        Classify each day as BEAR / SIDEWAYS / BULL.
        Loads and applies per-coin scaler + windows from the model bundle.
        """
        bundle = self._load_model(coin)
        model = bundle["model"]
        state_to_label = bundle["state_to_label"]
        scaler = bundle.get("scaler")    # may be None for legacy models

        vol_window = bundle.get("vol_window", 10)
        trend_window = bundle.get("trend_window", 20)

        obs = self._compute_observations(daily, vol_window, trend_window)
        if len(obs) == 0:
            return pd.Series(dtype="object", name="regime")

        # Apply same scaling that was used during training
        if scaler is not None:
            obs_input = scaler.transform(obs.values)
        else:
            obs_input = obs.values

        # Viterbi decode
        hidden_states = model.predict(obs_input)
        labels = pd.Series([state_to_label[int(s)] for s in hidden_states],
                            index=obs.index, name="regime")

        if self.apply_smoothing:
            labels = self._apply_confirmation_dwell(labels)
        return labels

    def classify_current(self, coin: str, daily: pd.DataFrame) -> str:
        """Get the regime for the most recent day. Used in live trading."""
        series = self.classify_series(coin, daily)
        return str(series.iloc[-1]) if len(series) else "SIDEWAYS"

    def get_regime_probabilities(self, coin: str, daily: pd.DataFrame) -> pd.DataFrame:
        """Per-day posterior probability for each regime label."""
        bundle = self._load_model(coin)
        model = bundle["model"]
        state_to_label = bundle["state_to_label"]
        scaler = bundle.get("scaler")
        vol_window = bundle.get("vol_window", 10)
        trend_window = bundle.get("trend_window", 20)

        obs = self._compute_observations(daily, vol_window, trend_window)
        if len(obs) == 0:
            return pd.DataFrame()

        obs_input = scaler.transform(obs.values) if scaler is not None else obs.values
        log_proba = model.predict_proba(obs_input)

        labels_unique = sorted(set(state_to_label.values()))
        result = pd.DataFrame(index=obs.index)
        for label in labels_unique:
            state_indices = [s for s, l in state_to_label.items() if l == label]
            result[label] = log_proba[:, state_indices].sum(axis=1)
        return result

    def _apply_confirmation_dwell(self, raw: pd.Series) -> pd.Series:
        """Smoothing — same hysteresis logic as rule-based classifier."""
        out = pd.Series(index=raw.index, dtype="object")
        state = raw.iloc[0]
        days_in_state = 1
        candidate = None
        confirm_count = 0
        out.iloc[0] = state

        for i in range(1, len(raw)):
            days_in_state += 1
            label = raw.iloc[i]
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
            out.iloc[i] = state
        return out
