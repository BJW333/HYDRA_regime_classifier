# How to Run

Step-by-step from fresh clone to trained ML classifier.

---

## Prerequisites

- Python 3.10+
- ~15 minutes
- Internet connection (for data fetch)

---

## Step 1 — Install dependencies (~2 min)

```bash
pip install pandas numpy scikit-learn joblib yfinance ccxt requests matplotlib
```

You probably already have most of these. The new ones are likely `yfinance`, `ccxt`, and `joblib`.

---

## Step 2 — Fetch 5 years of daily OHLCV (~3-5 min)

```bash
python3 fetch_5yr_data.py
```

Pulls 5 years of daily data for SOL, ETH, LINK, AVAX, BTC. Tries yfinance first (simplest), falls back to CCXT/Binance if blocked, then CryptoCompare as last resort. Saves to `data/historical_5yr/`.

Expected output:
```
======================================================================
  FETCHING 5 YEARS OF DAILY DATA
======================================================================
  Symbols: ['BTC', 'ETH', 'SOL', 'LINK', 'AVAX']

  BTC:
    yfinance: BTC-USD from 2021-XX-XX to 2026-XX-XX
    ✓ yfinance: 1825 bars  (2021-06-06 → 2026-06-06)
    Saved → data/historical_5yr/BTC_USD_daily.csv
  ETH: [similar]
  SOL: [similar]
  LINK: [similar]
  AVAX: [similar]
```

If any single coin fails all three sources, the rest still work. SOL only has ~5.5 years of history (launched March 2020), other coins have longer.

---

## Step 3 — Train and validate ML classifier (~5-8 min)

```bash
python3 scripts/train_ml_5yr.py
```

This will:
1. Generate ground-truth labels using locked v3.1 rules
2. Build the 11-feature matrix
3. Train Logistic Regression with 5-fold walk-forward
4. Train Random Forest with 5-fold walk-forward
5. Apply strict GO/NO-GO criteria
6. Save the winning model to `reports/ml_5yr_model.joblib` if one passes

### Expected output if ML works

```
  ML CLASSIFIER ON 5 YEARS OF DATA
  ================================
  Total samples: 5800  (BEAR=3100, SIDEWAYS=2100, BULL=600)

  MODEL 2: RANDOM FOREST
    Fold 1: BEAR F1=0.71  BULL F1=0.62  macro=0.65
    Fold 2: BEAR F1=0.74  BULL F1=0.58  macro=0.67
    Fold 3: BEAR F1=0.72  BULL F1=0.61  macro=0.66
    Fold 4: BEAR F1=0.69  BULL F1=0.60  macro=0.64
    Fold 5: BEAR F1=0.75  BULL F1=0.55  macro=0.67
  → Avg BEAR F1: 0.722 ± 0.022   BULL F1: 0.592   folds≥0.65: 5/5

  GO / NO-GO ASSESSMENT
  ====================
  Random Forest:
    Avg BEAR F1: 0.722  ✓ > baseline 0.654
    Std:         0.022  ✓ < 0.15
    Folds≥0.65:  5/5    ✓
    VERDICT:     GO

  ✓ WINNING MODEL: Random Forest  (avg F1 = 0.722)
  ✓ Final model saved → reports/ml_5yr_model.joblib
```

### Expected output if ML fails validation

```
  Random Forest:
    Avg BEAR F1: 0.642  ✗ < baseline 0.654
    VERDICT:     NO-GO

  ✗ NO ML MODEL PASSED VALIDATION — keep rule-based v3.1
```

Either outcome is useful information. The walk-forward validation framework is the same as before — it'll honestly reject overfit models.

---

## Step 4 (optional) — Inspect feature importance

If Random Forest wins, `reports/ml_5yr_feature_importance.csv` shows which features mattered most. Helpful for understanding what's driving classifications.

---

## Step 5 (optional) — Re-run rule-based grid search

If you want to also regrid the rule-based classifier on the new 5-year ground truth:

```bash
python3 scripts/label_regimes_v31.py        # regenerate labels on 5yr data
python3 scripts/evaluate_v3.py              # regrid bear classifier
python3 scripts/evaluate_bull_v31.py        # regrid bull classifier
```

This may improve the rule-based version too, since it'll have 5x more training data for the grid search.

---

## What you'll have after this

```
regime_classifier/
├── data/historical_5yr/                    # populated
│   ├── BTC_USD_daily.csv
│   ├── ETH_USD_daily.csv
│   ├── SOL_USD_daily.csv
│   ├── LINK_USD_daily.csv
│   └── AVAX_USD_daily.csv
└── reports/
    ├── ml_5yr_model.joblib                 # trained model (if validated)
    ├── ml_5yr_classifier_metrics.json      # accuracy report
    └── ml_5yr_feature_importance.csv       # feature importances
```

The `.joblib` file is the trained model. Use it via:

```python
from classifier.ml_classifier import MLRegimeClassifier
clf = MLRegimeClassifier()   # auto-loads the model
labels = clf.classify_series(daily, btc_daily)
```

---

## Sanity testing the classifier output

After training, you can spot-check outputs on a known period:

```python
import pandas as pd
from classifier.ml_classifier import MLRegimeClassifier

clf = MLRegimeClassifier()
sol = pd.read_csv("data/historical_5yr/SOL_USD_daily.csv",
                   index_col=0, parse_dates=True)
btc = pd.read_csv("data/historical_5yr/BTC_USD_daily.csv",
                   index_col=0, parse_dates=True)

labels = clf.classify_series(sol, btc)
print(labels.value_counts())
print(labels.tail(30))   # last 30 days of classifications
```

Check that:
- Bull periods classified during known SOL rallies (2021 H1, 2024 H2)
- Bear periods during the 2022 crash and any major drops
- Sideways during the consolidation periods

If those look wrong, the model has issues. If they look right, you can trust it for integration.

---

## Troubleshooting

**"yfinance not installed"** — `pip install yfinance`

**Some coins fail all 3 sources** — Usually means rate limiting from your IP. Wait 10 minutes and retry. Or use a VPN.

**Random Forest fold 1 F1 = 0** — The first fold has only training data from the earliest period. If your coin (SOL) was illiquid back then, indicators are noisy. This is usually fine since later folds compensate.

**ML doesn't beat rule-based** — Genuine outcome. Stick with rule-based. Try sourcing 10+ years of data (BTC and ETH have it) if you want one more attempt.

---

## Next steps after this

If ML validates well:
1. Test the trained model on out-of-sample data (last 3-6 months)
2. Compare ML labels to your eye-ball analysis of recent price action
3. Once you trust it, integrate into HYDRAGRID (see `docs/INTEGRATION.md`)

If ML doesn't validate:
1. Try widening features in `ml_features.py`
2. Try XGBoost (similar to Random Forest, slightly different)
3. Accept the rule-based ceiling and pivot strategy
