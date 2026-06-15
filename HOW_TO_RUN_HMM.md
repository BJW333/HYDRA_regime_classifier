# HMM Regime Classifier — How to Run

The HMM (Hidden Markov Model) approach is fundamentally different from supervised ML:
it **discovers** regimes from data rather than predicting pre-labeled regimes.

Based on:
- Oprea & Bâra 2026 (R² 0.91, Sharpe 1.01 on Bitcoin)
- Giudici & Abu Hashish 2020 (clean BTC bull/stable/bear separation)
- Koki et al. 2022 (4-state HMM best for crypto returns)

---

## Quick start

```bash
# Install hmmlearn if not already
pip install hmmlearn joblib

# Step 1: Train HMM models (one per coin)
python3 scripts/train_hmm.py

# Step 2: Visual + quantitative validation
python3 scripts/validate_hmm.py

# Output:
#   reports/hmm_{COIN}_model.joblib      # trained model per coin
#   reports/hmm_state_assignments.csv    # regime labels per date per coin
#   reports/hmm_diagnostics.json         # transition probs, durations, etc.
#   reports/hmm_validation_{COIN}.png    # regime overlay charts
#   reports/hmm_event_validation.csv     # match against known events
```

---

## What to expect

### From train_hmm.py

For each coin, you'll see:
```
SOL:
  Observations: 1815 rows  (2021-06-06 → 2026-06-05)
  Selecting best K via BIC:
    K=2: log-likelihood=  4567.21  BIC= -8923.12
    K=3: log-likelihood=  4892.45  BIC= -9201.87   ← lowest BIC = best
    K=4: log-likelihood=  4945.12  BIC= -9156.32
    K=5: log-likelihood=  4972.84  BIC= -9018.45
  → Best K: 3
  State → label mapping:
    State 0 → BEAR        (mean ret = -0.0102, mean vol = 0.0521)
    State 1 → SIDEWAYS    (mean ret = +0.0008, mean vol = 0.0288)
    State 2 → BULL        (mean ret = +0.0095, mean vol = 0.0412)
  Regime distribution: {'SIDEWAYS': 1023, 'BULL': 432, 'BEAR': 360}
  Avg regime duration: BEAR=15.2d  SIDEWAYS=22.4d  BULL=16.8d
```

The key signals you want to see:
- Best K is **3** (matches the bull/sideways/bear model)
- Mean returns are clearly separated (negative for bear, positive for bull)
- Average durations are 10-30 days (matches the Oprea paper's findings of 14.8-22.4d)
- Total transitions is reasonable (not too noisy, not too sticky)

### From validate_hmm.py

You'll get:
1. **Per-coin charts** with regime colors overlaid on price
2. **Event matching** against known crypto events (Luna collapse, FTX, ATHs, etc.)

The visual check is the MOST IMPORTANT validation. You should see:
- Red shading during obvious crashes (2022 May, Nov)
- Green shading during obvious rallies (2021 H2, 2024 Q4)
- Gray during sideways periods

If the colors line up with what you'd intuitively expect, the HMM is working.

---

## Using the HMM classifier in code

```python
from classifier.hmm_classifier import HMMRegimeClassifier
import pandas as pd

clf = HMMRegimeClassifier()   # auto-loads all trained models

# Load some daily data
sol_daily = pd.read_csv("data/historical_5yr/SOL_USD_daily.csv",
                         index_col=0, parse_dates=True)

# Get regime per day
regimes = clf.classify_series("SOL", sol_daily)
print(regimes.tail(30))     # last 30 days

# For live trading — just get current regime
current = clf.classify_current("SOL", sol_daily)
print(f"SOL is currently in {current} regime")

# For probabilistic decisions — get state posteriors
probs = clf.get_regime_probabilities("SOL", sol_daily)
print(probs.tail(5))
#             BEAR  SIDEWAYS    BULL
# 2026-06-01  0.02     0.08    0.90
# 2026-06-02  0.01     0.05    0.94
# ...
```

---

## How HMM differs from supervised ML (and why it works)

| Aspect | Supervised ML (failed) | HMM (this approach) |
|---|---|---|
| Needs labels? | Yes (forward-looking) | No (unsupervised) |
| Handles regime change? | Poorly | Built-in (transition matrix) |
| Nonstationarity? | Hurts performance | Designed for it |
| Output type | Hard labels | Probabilistic state |
| Interpretability | Black box | Transparent (state means/vars) |
| Training data needed | Lots | Less (5 years is plenty) |

The supervised approach failed because it tried to predict labels we made up from forward-looking 60-day windows. HMM doesn't need labels — it finds the regimes by clustering days with similar statistical behavior (return + volatility).

---

## Troubleshooting

**"hmmlearn not installed"** — `pip install hmmlearn`

**"K=3 did not converge"** — Try increasing `n_iter` in train_hmm.py (default 200). Crypto data sometimes needs more iterations.

**"Best K = 4 or 5"** — This is fine. The script handles up to K=5. Just note that K=4 means we get BEAR/SIDEWAYS_DOWN/SIDEWAYS_UP/BULL. Trading strategy can treat both SIDEWAYS_* as plain SIDEWAYS.

**Regimes look wrong** — Check the validation chart. If a known crash period (e.g., May 2022 Luna) isn't red, something is off. Most likely cause: 10-day volatility window is too short or too long. Try `vol_window=20` in `compute_observations()`.

**Mean returns aren't clearly separated** — Could indicate the coin doesn't have distinct regimes in this period. Some altcoins are pure noise. Less concerning if K=2 is chosen as best (means HMM correctly identified there are only 2 regimes).

---

## Next steps after validation

If HMM passes (regimes match real events visually):

1. **Compare to rule-based v3.1** — count how many days disagree
2. **Backtest the strategy with HMM labels** — see if P&L improves
3. **Integrate into HYDRAGRID** — swap `regime_classifier.py` for `hmm_classifier.py`

If HMM fails (regimes don't match real events):

1. **Try different feature combinations** — maybe add 30-day return as 3rd dimension
2. **Try Bayesian HMM** — non-homogeneous transition probabilities
3. **Accept that crypto retail-scale regimes are too noisy** — stick with rule-based
