# Regime Classifier

**Standalone three-state crypto regime classifier (BULL / SIDEWAYS / BEAR).**

Built and validated independently from any trading strategy. Output is per-coin, per-day labels you can plug into any system once accuracy meets your bar.

---

## What this is

A classifier — nothing more. It takes daily OHLCV data and produces one label per day per coin:

- `BULL` — sustained uptrend, suitable for HODL
- `SIDEWAYS` — oscillating, suitable for grid/mean-reversion
- `BEAR` — sustained downtrend, suitable for cash/short

This repo is intentionally separate from any trading strategy. The plan is to validate accuracy here first, then integrate downstream once you trust the output.

---

## Repo layout

```
regime_classifier/
├── README.md                              # this file
├── HOW_TO_RUN.md                          # step-by-step instructions
│
├── fetch_5yr_data.py                      # pulls 5yr daily OHLCV (yfinance/ccxt/cc)
│
├── classifier/                            # the classifier code
│   ├── regime_classifier.py               # rule-based (current production)
│   ├── ml_classifier.py                   # ML wrapper (drop-in when model trained)
│   ├── ml_features.py                     # feature engineering for ML
│   └── __init__.py
│
├── scripts/                               # train + evaluate
│   ├── label_regimes_v3.py                # locked rules v3 (strict bull)
│   ├── label_regimes_v31.py               # locked rules v3.1 (relaxed bull) — current
│   ├── evaluate_v3.py                     # bear classifier grid search
│   ├── evaluate_bull_v31.py               # bull classifier grid search
│   ├── evaluate_ml.py                     # ML walk-forward (1-year)
│   └── train_ml_5yr.py                    # ML walk-forward (5-year — full upgrade)
│
├── data/historical_5yr/                   # daily OHLCV (gets populated by fetch_5yr_data.py)
│
├── reports/                               # outputs + locked params
│   ├── winning_params_v31.json            # current locked params
│   ├── regime_ground_truth_v31.csv        # labeled training data
│   ├── grid_search_bear_v3.csv            # all bear param combinations tested
│   ├── grid_search_bull_v31.csv           # all bull param combinations tested
│   └── ml_5yr_model.joblib                # trained ML model (after training)
│
└── docs/
    ├── ACCURACY.md                        # current accuracy + how to test
    └── INTEGRATION.md                     # how to plug into HYDRAGRID later
```

---

## Quick start

### Three commands, ~15 minutes total

```bash
# Install dependencies
pip install pandas numpy scikit-learn joblib yfinance ccxt requests matplotlib

# Step 1: Get 5 years of daily data
python3 fetch_5yr_data.py

# Step 2: Train ML classifier with walk-forward validation
python3 scripts/train_ml_5yr.py

# Done. Output tells you whether ML beats the rule-based baseline.
```

See `HOW_TO_RUN.md` for detailed walkthrough and expected output.

---

## Current accuracy (rule-based v3.1)

Validated on 364 days of held-out test data:

| State | F1 Score | Recall | Precision |
|---|---|---|---|
| **BEAR** | **0.654** | 0.83 | 0.54 |
| **BULL** | 0.35 train | — | — |
| **SIDEWAYS** | (default) | — | — |

After upgrading to 5-year data with ML (expected):

| State | F1 Score (target) | Expected lift |
|---|---|---|
| **BEAR** | 0.72-0.78 | +7-12pp |
| **BULL** | 0.55-0.70 | +20-30pp |

The ML upgrade is the path to actually-good accuracy. The rule-based ceiling on 1 year of data is ~0.65 — we've hit it. To go higher, ML needs more data.

See `docs/ACCURACY.md` for the full breakdown.

---

## Using the classifier

### Rule-based (production-ready now)

```python
from classifier.regime_classifier import (
    combined_classify, BinaryParams, BullParams
)
import json

# Load locked parameters
with open("reports/winning_params_v31.json") as f:
    params = json.load(f)
bear_params = BinaryParams(**params["bear"]["params"])
bull_params = BullParams(**params["bull"]["params"])

# Classify
labels = combined_classify(daily_ohlcv, btc_daily, bear_params, bull_params)
# labels["combined"] is a Series of "CASH" | "HODL" | "GRID" per day
```

### ML-based (after training)

```python
from classifier.ml_classifier import MLRegimeClassifier

clf = MLRegimeClassifier()  # auto-loads reports/ml_5yr_model.joblib
labels = clf.classify_series(daily_ohlcv, btc_daily)
# Returns Series of "BULL" | "SIDEWAYS" | "BEAR" per day
```

Same interface, different internals. Swap based on which has higher accuracy.

---

## When to integrate with HYDRAGRID

Once you trust the classification accuracy. Suggested criteria:

- Bear F1 ≥ 0.70 on walk-forward (currently 0.65 — needs 5yr ML)
- Bull F1 ≥ 0.60 on walk-forward (currently 0.35 — major upgrade needed)
- Stable across multiple market periods (no fold below 0.60)

Once those bars are met, see `docs/INTEGRATION.md` for how to plug it into the trading bot.

---

## What's not in this repo

- Trading logic
- Backtest engine
- Live execution code
- Strategy P&L analysis

Those live in HYDRAGRID. This repo is purely about producing accurate regime labels.

---

## Locked parameters (current)

From `reports/winning_params_v31.json`:

```json
{
  "bear": {
    "adx_threshold": 22.0,
    "ma50_slope_threshold": -0.02,
    "btc_dd_threshold": -0.15,
    "vote_threshold": 1,
    "confirmation_days": 5,
    "dwell_days": 5
  },
  "bull": {
    "adx_threshold": 22.0,
    "ma200_offset_threshold": 0.08,
    "ma50_slope_threshold": 0.02,
    "momentum_threshold": 0.05,
    "vote_threshold": 1,
    "confirmation_days": 2,
    "dwell_days": 5
  }
}
```

These came from grid search across thousands of parameter combinations. Locked after train/test validation.

---

## License

MIT — your code, do what you want with it.
