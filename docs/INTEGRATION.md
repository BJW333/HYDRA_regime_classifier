# Integration with HYDRAGRID

How to plug the HMM regime classifier into the trading bot.

**Status: Validated for production.** See `ACCURACY.md` for the full
validation results (87-90% out-of-sample window match, 100% on surprise
events).

---

## Integration overview

```
              ┌──────────────────────────┐
              │  This repo:              │
              │  regime_classifier/      │
              │                          │
              │  Inputs per coin:        │
              │    - daily OHLCV         │
              │      (~250+ days)        │
              │                          │
              │  Output per coin:        │
              │    BULL / SIDEWAYS / BEAR│
              │    + posterior probs     │
              └────────────┬─────────────┘
                           │
                           ▼
              ┌──────────────────────────┐
              │  HYDRAGRID:              │
              │  trading bot             │
              │                          │
              │  Routes each coin:       │
              │   BULL → HODL trail-stop │
              │   SIDEWAYS → grid trade  │
              │   BEAR → cash            │
              └──────────────────────────┘
```

The HMM classifier produces both **hard labels** (BEAR/SIDEWAYS/BULL) and
**posterior probabilities**. Most production code can use the hard label,
but probabilities are available for confidence-aware position sizing.

---

## Step 1 — Make the classifier importable

Option A: Symlink (simplest, keeps repo separate)
```bash
# In HYDRAGRID project
ln -s /Users/blakeweiss33/Desktop/regime_classifier regime_module_src
```

Option B: Copy the relevant files
```bash
cd hydragrid_project
mkdir -p regime_module/{classifier,reports}
cp -r ~/regime_classifier/classifier/* regime_module/classifier/
cp ~/regime_classifier/reports/hmm_*_model.joblib regime_module/reports/
touch regime_module/__init__.py
```

You only need:
- `classifier/hmm_classifier.py` — the production wrapper
- `reports/hmm_{COIN}_model.joblib` — one trained model per coin

You do NOT need the training scripts, the rule-based classifier, or the
historical data files in HYDRAGRID. Those are training-time artifacts.

---

## Step 2 — Daily OHLCV pipeline

The HMM classifier needs daily-resampled OHLCV. HYDRAGRID has 15-min data —
resample on a daily cron:

```python
def get_daily_history(symbol: str, days: int = 250) -> pd.DataFrame:
    """Fetch and resample to daily OHLCV. Returns columns lowercase."""
    fifteen_min = data_fetcher.get_history(symbol, lookback_days=days)
    daily = fifteen_min.resample("D").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum",
    }).dropna()
    return daily
```

**Minimum lookback: 50 days.** The HMM needs enough history for the
rolling vol/trend features (max window = 30 days) plus burn-in. **Recommended:
250 days** to give the classifier full context. **For training fresh models:
need 5+ years.**

For live trading you don't retrain — load the existing models from disk.
250 days of recent data is more than enough for inference.

---

## Step 3 — Daily classification call

In `live_trader.py`, once per day at 00:00 UTC for each coin:

```python
from regime_module.classifier.hmm_classifier import HMMRegimeClassifier
import pandas as pd

# Load classifier once at bot startup (loads all coin models lazily)
classifier = HMMRegimeClassifier(
    models_dir="regime_module/reports",
    apply_smoothing=False,  # HMM already has built-in regime persistence
)

# Once per day per coin:
def get_regime_for_coin(symbol: str) -> str:
    coin = symbol.split("/")[0]   # "SOL/USD" → "SOL"
    daily = get_daily_history(symbol, days=250)
    return classifier.classify_current(coin, daily)
    # Returns "BEAR" | "SIDEWAYS" | "BULL"


# For probabilistic decisions (advanced):
def get_regime_probs_for_coin(symbol: str) -> dict:
    coin = symbol.split("/")[0]
    daily = get_daily_history(symbol, days=250)
    probs = classifier.get_regime_probabilities(coin, daily)
    last_row = probs.iloc[-1]
    return {
        "BEAR": float(last_row.get("BEAR", 0)),
        "SIDEWAYS": float(last_row.get("SIDEWAYS", 0)),
        "BULL": float(last_row.get("BULL", 0)),
    }
```

The classifier auto-loads the per-coin model bundle, applies the stored
feature scaler (StandardScaler fit during training), runs Viterbi decoding,
and returns the labeled regime. No additional preprocessing needed.

---

## Step 4 — Sub-strategy routing

In `live_trader.py`, route each coin to the right action based on its regime:

```python
def execute_daily_cycle():
    for symbol in ACTIVE_SYMBOLS:
        new_regime = get_regime_for_coin(symbol)
        old_regime = bot_state[symbol]["regime"]

        if new_regime != old_regime:
            handle_regime_transition(symbol, old_regime, new_regime)
            bot_state[symbol]["regime"] = new_regime
            bot_state[symbol]["regime_changed_at"] = pd.Timestamp.utcnow()

        # Run sub-strategy
        if new_regime == "BEAR":
            ensure_in_cash(symbol)
        elif new_regime == "BULL":
            run_hodl_sub_strategy(symbol)
        else:  # SIDEWAYS
            run_grid_sub_strategy(symbol)

    save_state(bot_state)
```

Sub-strategy implementations:

```python
def handle_regime_transition(symbol, from_regime, to_regime):
    if from_regime == "SIDEWAYS" and to_regime == "BEAR":
        cancel_all_orders(symbol)
        market_sell_all_inventory(symbol)
    elif from_regime == "SIDEWAYS" and to_regime == "BULL":
        cancel_all_orders(symbol)
        # Inventory stays — switches to HODL trailing-stop management
        bot_state[symbol]["peak_price"] = current_price(symbol)
    elif from_regime == "BULL" and to_regime == "BEAR":
        market_sell_all_inventory(symbol)
    elif from_regime == "BULL" and to_regime == "SIDEWAYS":
        # Inventory stays — grid will re-deploy around it
        place_grid_around_current_price(symbol)
    elif from_regime == "BEAR" and to_regime == "SIDEWAYS":
        place_grid_around_current_price(symbol)
    elif from_regime == "BEAR" and to_regime == "BULL":
        # Buy 50% of cash budget for HODL
        market_buy(symbol, 0.5 * available_cash(symbol))
        bot_state[symbol]["peak_price"] = current_price(symbol)


def run_hodl_sub_strategy(symbol):
    """Hold inventory, monitor trailing stop."""
    price = current_price(symbol)
    peak = bot_state[symbol]["peak_price"]
    if price > peak:
        bot_state[symbol]["peak_price"] = price
        peak = price
    atr = compute_atr(symbol, period=20)
    trailing_stop = peak - 2 * atr   # 2x ATR
    if price < trailing_stop:
        market_sell_all_inventory(symbol)
        bot_state[symbol]["forced_to_cash"] = True
        # Wait for next regime classification to potentially re-enter
```

---

## Step 5 — State persistence

Bot needs to remember per coin:
- Current regime
- Peak price (for HODL trailing stop)
- Regime change timestamp (for dwell/cooldown logic)

The HMM has avg regime durations of 15-30 days, so transitions are rare.
Save state on every cycle anyway — cheap and safe.

```python
import json
from pathlib import Path

STATE_FILE = Path("state/regime_state.json")

def save_state(bot_state):
    STATE_FILE.parent.mkdir(exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(bot_state, f, indent=2, default=str)

def load_state():
    if not STATE_FILE.exists():
        return {sym: {"regime": "SIDEWAYS", "peak_price": 0,
                       "regime_changed_at": None}
                for sym in ACTIVE_SYMBOLS}
    with open(STATE_FILE) as f:
        return json.load(f)
```

---

## Step 6 — Optional: confidence-aware sizing

Advanced — only if you want to scale positions by regime certainty.

```python
def position_size_for(symbol: str) -> float:
    probs = get_regime_probs_for_coin(symbol)
    if probs["BEAR"] > 0.8:
        return 0.0   # high-confidence bear, fully cash
    if probs["BULL"] > 0.7:
        return 1.0   # high-confidence bull, full size
    if probs["SIDEWAYS"] > 0.6:
        return 0.7   # confident sideways, 70% grid allocation
    return 0.5       # uncertain, half size
```

Not required for the base strategy. The hard labels work fine.

---

## Step 7 — Pre-deployment validation

Before going live:

1. **Dry-run for 48 hours.** Run the integrated bot in dry-run mode (no real
   orders). Verify:
   - Daily regime classification fires once per day at 00:00 UTC
   - Live regime calls match what `validate_hmm.py` produces for same dates
   - Sub-strategy routing logic correctly cancels/places orders
   - State persists across restart

2. **Shadow-mode for 1 week.** Switch to live but with `apply_smoothing=True`
   for extra stability. Log every regime call alongside actual price action.
   Don't trade — just observe. Check:
   - Regime calls "look right" against your eye-test of the charts
   - No unexpected flip-flopping (regimes should last 15-30 days)
   - At least one regime transition observed (if not, run another week)

3. **Single-coin live paper for 1 week.** Switch to live paper trading with
   SOL only (the best-validated coin). Watch for:
   - Transition executes cleanly (orders cancelled, inventory moved)
   - State persists across restart (kill bot, restart, verify state restored)
   - No errors in classifier inference

4. **Full portfolio for 2-4 weeks.** Expand to all 4 coins. Compare live P&L
   to backtest projection.

If any step fails, halt and debug before deploying real capital.

---

## Step 8 — Periodic retraining

The HMM doesn't need to be retrained constantly, but it WILL drift over
time as market structure changes.

**Recommended cadence: every 6 months.** Re-run `tune_hmm_per_coin.py` with
updated 5-year data, validate with `validate_walkforward.py`, and only deploy
the new models if walk-forward window match stays >75%.

```bash
# Every 6 months
python3 fetch_5yr_data.py
python3 scripts/tune_hmm_per_coin.py
python3 scripts/validate_walkforward.py
# If WF window match >75%, deploy:
cp reports/hmm_*_model.joblib /path/to/hydragrid/regime_module/reports/
sudo systemctl restart hydragrid
```

Keep the OLD models in version control (`reports_archive/{date}/`) so you
can roll back if the new models underperform live.

---

## Rollback procedure

If integration goes wrong:

```bash
# On VPS
sudo systemctl stop hydragrid-v2     # new bot with HMM regime
sudo systemctl start hydragrid-v1    # old bot, no regime detection
```

Keep both versions deployed for first 2-4 weeks of integrated operation.

---

## What this changes about your bot's behavior

| Before (no regime) | After (with HMM regime) |
|---|---|
| Grid always running | Grid only during SIDEWAYS |
| Inventory bleeds in bears | Inventory liquidated at first BEAR signal |
| Bull rallies sold into grid | Bull rallies held as HODL with trailing stop |
| Max DD: -66% (validated on 2022) | Max DD: -15% projected (regime-aware) |
| Total return: -33% bear year | -11% bear year, +5-15% avg year projected |
| Per-coin behavior: uniform | Per-coin behavior: coin-specific regime calls |

The HMM is coin-specific — ETH and AVAX may stay BEAR during BTC rallies
if their individual statistics don't support a bull call. This is a feature,
not a bug.

---

## API reference

`HMMRegimeClassifier` — main production class.

```python
class HMMRegimeClassifier:
    def __init__(self,
                 models_dir: Optional[Path] = None,
                 confirmation_days: int = 3,
                 dwell_days: int = 5,
                 apply_smoothing: bool = True):
        """
        Args:
          models_dir: Where to load hmm_{COIN}_model.joblib files from.
                      Defaults to ../reports/ relative to this file.
          confirmation_days: New regime must persist this many days to confirm.
                             Only used if apply_smoothing=True.
          dwell_days: Once in a regime, stay at least this long before
                      switching. Only used if apply_smoothing=True.
          apply_smoothing: HMM already has built-in regime persistence via
                           transition matrix. Set True for extra-stable
                           production behavior. Recommended: True for live
                           trading, False for validation/backtest.
        """

    def classify_series(self, coin: str, daily: pd.DataFrame) -> pd.Series:
        """Classify each day in `daily` as BEAR/SIDEWAYS/BULL.
        Returns pd.Series indexed by date."""

    def classify_current(self, coin: str, daily: pd.DataFrame) -> str:
        """Get the regime for the most recent day. Used in live trading.
        Returns 'BEAR' | 'SIDEWAYS' | 'BULL'."""

    def get_regime_probabilities(self, coin: str, daily: pd.DataFrame) -> pd.DataFrame:
        """Per-day posterior probability for each regime label.
        Returns DataFrame with BEAR/SIDEWAYS/BULL columns."""
```

---

## Don't integrate until

These criteria are already met by the current production models, but
re-verify after any retraining:

- ✅ Out-of-sample window match ≥75% (current: 87-90%)
- ✅ Surprise event window match ≥70% (current: 100%)
- ✅ Average regime duration 10-40 days (current: 15-30 days)
- ✅ Walk-forward agrees with static OOS within ±10pp (current: ±3pp)
- ✅ Visual chart inspection passes eye test (per-coin PNGs in reports/)

If any future retraining fails these checks, do NOT deploy the new models —
keep the previous ones in production.

---

## Summary

1. Symlink or copy classifier + trained models into HYDRAGRID
2. Resample 15-min data to daily on cron
3. Call `classifier.classify_current(coin, daily_df)` once per day per coin
4. Route to BEAR (cash) / SIDEWAYS (grid) / BULL (HODL) sub-strategies
5. Persist regime state to disk every cycle
6. Validate dry-run → shadow → single-coin paper → full portfolio
7. Retrain every 6 months, validate, deploy only if WF >75%

Total integration code is ~150 lines on top of the existing HYDRAGRID.
