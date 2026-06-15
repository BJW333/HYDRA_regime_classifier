# HYDRA Regime Classifier

**Per-coin Hidden Markov Model that classifies crypto daily price action into
three regimes: BULL / SIDEWAYS / BEAR.**

This is the brain of the HYDRA trading system. The two trading sleeves consult
it every cycle to decide whether to trade or sit in cash:

- [HYDRAGRID](https://github.com/BJW333/HYDRAGRID) — trades in **SIDEWAYS**, liquidates to cash on **BEAR**
- [HYDRAFLOW](https://github.com/BJW333/hydraflow_project) — trades only in **BULL**, flat otherwise
- **HYDRA_regime_classifier** (this repo) — produces the regime label both sleeves gate on

---

## What it is

An **anchored Gaussian HMM**, trained per coin (separate model for SOL, ETH,
LINK, AVAX), with K=3 hidden states mapped to BEAR / SIDEWAYS / BULL. Optional
confirmation/dwell smoothing reduces label flicker so the trading sleeves don't
whipsaw on single-day regime flutter.

The four trained models ship in this repo (`reports/hmm_*_model.joblib`, ~2-3KB
each), so it runs out of the box without retraining.

> A note on prior versions: this repo also contains earlier rule-based and ML
> classifier code (`regime_classifier.py`, `ml_classifier.py`) kept for
> reference. **The HMM is the production classifier** — it's what the live bots
> load. The rule-based path was the v3.1 baseline the HMM superseded.

---

## Public API

The interface the live bots use:

```python
from classifier.hmm_classifier import HMMRegimeClassifier

clf = HMMRegimeClassifier(models_dir="reports")

# live: regime for the most recent day
regime = clf.classify_current("SOL", daily_ohlcv_df)   # -> "BULL" | "SIDEWAYS" | "BEAR"

# full history of labels
labels = clf.classify_series("SOL", daily_ohlcv_df)    # -> pd.Series

# per-day posterior probabilities for each regime
probs = clf.get_regime_probabilities("SOL", daily_ohlcv_df)
```

`daily_ohlcv_df` is a daily OHLCV frame; the classifier computes its own feature
pipeline (returns, volatility, trend) internally.

---

## Validation

Validated out-of-sample with roughly **85-90% window match** to held-out regime
segments across the four coins. Per-coin label distributions on the full
history:

| Coin | BEAR | SIDEWAYS | BULL |
|------|------|----------|------|
| SOL  | 13.4% | 42.1% | 44.5% |
| ETH  | 26.4% | 34.0% | 39.7% |
| LINK | 31.5% | 42.0% | 26.5% |
| AVAX | 23.0% | 55.7% | 21.4% |

A known characteristic: the HMM under-flags BEAR on SOL relative to its actual
drawdowns, which is why SOL is on a watch list in the downstream live bots. Full
validation detail is in `docs/ACCURACY.md`; the OOS report is in
`reports/oos_validation_report.json` (regenerate locally — gitignored).

---

## Repo layout

| path | role |
|------|------|
| `classifier/hmm_classifier.py` | **the production HMM classifier** (live API) |
| `classifier/regime_classifier.py`, `ml_classifier.py`, `ml_features.py` | earlier rule-based / ML versions (reference) |
| `reports/hmm_{SOL,ETH,LINK,AVAX}_model.joblib` | the four trained HMM models (shipped) |
| `scripts/train_hmm.py` | train the per-coin HMMs |
| `scripts/tune_hmm_per_coin.py` | per-coin hyperparameter tuning |
| `scripts/validate_hmm.py`, `validate_oos.py`, `validate_walkforward.py` | validation suite |
| `scripts/generate_labels.py` | export daily labels to CSV for the backtests to consume |
| `fetch_5yr_data.py` | pull 5yr daily OHLCV |
| `docs/ACCURACY.md`, `docs/INTEGRATION.md` | accuracy detail + integration notes |

## Run

```bash
pip install -r requirements.txt   # includes hmmlearn, scikit-learn==1.5.1

# the four models already ship in reports/ — to use them directly, just import
# HMMRegimeClassifier as shown above.

# to regenerate from scratch:
python fetch_5yr_data.py               # pull daily OHLCV (CSVs are gitignored)
python scripts/train_hmm.py            # train per-coin HMMs -> reports/*.joblib
python scripts/validate_oos.py         # out-of-sample validation
python scripts/generate_labels.py      # export daily label CSVs for backtests
```

> The trained models were pickled with scikit-learn 1.5.1. Use that version
> (pinned in `requirements.txt`) to load them without a version-mismatch warning.

## Status

In production — gating both HYDRA trading sleeves live in paper trading.
Research/educational code, not financial advice.

## License

MIT
