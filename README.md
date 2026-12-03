# Fraud Detection on PaySim: model, API and demo

A fraud detection system for mobile-money transactions, built end to end: data checks, leakage-safe evaluation, a tuned LightGBM model, a cost-based alert threshold, a FastAPI service, a Streamlit demo and a test suite.

> **Read this first.** PaySim is a *simulated* dataset. The numbers below show that the method works on this data; they are not a claim about real-world fraud detection. See [Limitations](#limitations).

<!-- Live demo: add the Hugging Face Space link here after deployment -->

## Results (test set, used once)

Fraud is rare: 8,213 of 6,362,620 transactions (0.129%). Accuracy is meaningless here (predicting "never fraud" scores 99.87%), so models are compared on precision-recall metrics.

| Model | PR-AUC | Recall at 90% precision |
|---|---|---|
| Logistic regression (baseline) | 0.688 | 0.386 |
| LightGBM, **robust** (tuned, recommended) | **0.962** | **0.885** |
| LightGBM, simple (2 trees, uses a simulator shortcut) | 0.995 | 0.994 |

*Recall at 90% precision* answers: "if at least 9 of every 10 alerts must be real fraud, what share of all fraud can we catch?"

### Why there are two LightGBM models

The simple model scores almost perfectly, and that is a warning sign, not a success. PaySim records balances in a way that makes a bookkeeping check on the sender's account (`new balance + amount - old balance`) separate fraud from normal traffic almost by itself. Two decision trees are enough to exploit it. Real banks do not leak fraud through bookkeeping like this.

So the project reports three levels honestly:

1. **Simple model (0.995):** exploits the simulator's accounting fingerprint. Shown for transparency, not as the headline result.
2. **Ablation:** with the sender-balance features removed, performance collapses (validation PR-AUC 0.28), showing how much the model leaned on that signal.
3. **Robust model (0.962):** built without the accounting-check feature, tuned with Optuna (TPE) on the validation set. This is the number to trust.

## Data and evaluation design

- **Data:** [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1), 6,362,620 transactions over 743 simulated hours. Fraud only occurs in `TRANSFER` and `CASH_OUT`, so the model is trained and used on those two types (2,770,409 rows); other types are reported as "not scored".
- **Split by whole time steps, not random rows.** Fraud in PaySim often appears as a pair (a TRANSFER and a CASH_OUT with the same amount in the same step). A random row split would put one half in training and the other in test, which leaks the answer. Steps are split in blocks of 24 hours, randomly within each block, which keeps pairs together and keeps the fraud rate similar across sets.

| Set | Rows | Fraud | Fraud rate |
|---|---|---|---|
| Train | 2,001,433 | 5,833 | 0.291% |
| Validation | 331,845 | 1,026 | 0.309% |
| Test | 437,131 | 1,354 | 0.310% |

- **Test set touched once**, after all tuning and threshold decisions were made on validation data.
- **Imbalance** (about 340 normal per fraud) is handled with class weighting and early stopping, and judged with PR-AUC.

## Choosing the alert threshold

A model outputs a score from 0 to 1; someone has to decide how high a score must be to raise an alert. That is a business trade-off: more alerts catch more fraud but cost analysts' review time. The threshold was chosen with a **cost-based analysis**: each alert costs a review, each missed fraud costs its amount. Four sensitivity presets correspond to four assumed review costs, and are exposed in the API and the demo.

| Preset | Assumed review cost per alert | Alerts per 100,000 transactions | Precision | Recall |
|---|---|---|---|---|
| High sensitivity | 100 | 1,179 | 26.2% | 99.9% |
| Balanced (default) | 1,000 | 628 | 48.7% | 98.9% |
| Strict | 10,000 | 455 | 65.9% | 97.0% |
| Very strict | 100,000 | 278 | 94.6% | 85.1% |

*Measured on the validation set, per 100,000 scored (TRANSFER and CASH_OUT) transactions, for the robust model.* The cheaper a review is assumed to be, the more alerts the system is willing to raise. The strictest setting is the only one that reaches the 90%+ precision a human review team would usually want, at the price of missing about 15% of fraud.

Thresholds belong to a specific model: a threshold from the robust model means nothing for another model's scores.

## Project structure

```
fraud_app/            application package
  features.py         feature engineering (written in the Colab notebook, reused as-is
                      here, so training and serving compute identical features)
  validation.py       input checks for transactions
  model_loader.py     loads and validates the saved model bundles
  predictor.py        validate -> features -> model -> decision + reasons
  explain.py          per-prediction reasons (LightGBM feature contributions)
  service.py          rules between the API and the predictor
  schemas.py, api.py  FastAPI service
  ui_helpers.py       wording/formatting for the demo
streamlit_app.py      interactive demo
model_artifacts/      trained model bundles, threshold presets, sample transactions
notebooks/            training notebook (Colab)
tests/                pytest suite (stand-in model; no dataset needed)
Dockerfile            container for the API
```

Each model file is a bundle holding the model, the feature list, the threshold, test metrics and the library versions used in training. Loading warns if versions differ.

## Run it locally

Python 3.12 is recommended.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; use `source .venv/bin/activate` on Mac/Linux
pip install -r requirements.txt

python -m pytest                # run the tests
streamlit run streamlit_app.py  # demo at http://localhost:8501
uvicorn fraud_app.api:app       # API at http://127.0.0.1:8000/docs
```

### API

| Endpoint | Purpose |
|---|---|
| `GET /health` | service status and loaded models |
| `GET /models` | model facts and test metrics |
| `GET /presets` | sensitivity presets |
| `POST /predict` | score one transaction |
| `POST /predict/batch` | score up to 100 transactions |

Example body for `POST /predict`:

```json
{
  "transaction": {
    "step": 1, "type": "TRANSFER", "amount": 181.0,
    "oldbalanceOrg": 181.0, "newbalanceOrig": 0.0,
    "oldbalanceDest": 0.0, "newbalanceDest": 0.0
  },
  "sensitivity": "Balanced (default)"
}
```

Invalid input (unknown type, negative amount, conflicting options) returns HTTP 422 with a plain message instead of a score. Pick either a `sensitivity` preset or a custom `threshold`, not both.

### Docker (API)

```bash
docker build -t fraud-api .
docker run --rm -p 8000:8000 fraud-api
```

## Limitations

- **Simulated data.** Real fraud is messier, rarer and changes over time. These results do not transfer to a real bank.
- **Simulator artifacts.** Besides the accounting check, fraud amounts in PaySim are capped at 10,000,000, normal traffic volume collapses after about hour 400 (raising the fraud rate there), and a few fraud rows have zero amount. The robust model removes the largest shortcut but cannot remove the simulator's character.
- **Precision depends on how common fraud is.** Validation and test sets contain about 0.3% fraud among scored types; a real system would face far less, and precision would fall for the same threshold.
- **Cost assumptions.** The review costs behind the presets are assumptions, not measured figures.
- **Reasons are model signals, not proof.** The "why was this flagged" list shows which inputs pushed the score up. "Sender's balance before" appears because fraudulent transfers in this data drain the account, not because a high balance is suspicious on its own.
- **No monitoring.** There is no drift detection or retraining pipeline; this is a single trained-and-packaged model.

## Glossary

- **Class imbalance:** one outcome (fraud) is far rarer than the other.
- **PR-AUC (average precision):** one number summarizing the precision-recall trade-off; suited to rare events.
- **Precision:** of the alerts raised, the share that are real fraud.
- **Recall:** of all real fraud, the share that raised an alert.
- **Threshold:** the score above which a transaction becomes an alert.
- **Data leakage:** information in the training data that would not be available in real use, making results look better than they are.
- **Ablation:** removing a feature to measure how much the model depends on it.
- **Training/serving skew:** the model seeing slightly different inputs in production than in training; avoided here by reusing the exact same `features.py`.