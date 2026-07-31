# Credit Card Fraud Detection

An end-to-end machine learning project that detects fraudulent credit card transactions in a
severely imbalanced dataset (~0.17% fraud), with a full comparison of imbalance-handling
strategies and models, and a Streamlit app for interactive/batch scoring.

## Problem statement

Credit card fraud costs issuers and consumers billions of dollars annually. The core modeling
challenge isn't building *a* classifier — it's building one that performs well when the event
you care about (fraud) is extremely rare relative to normal transactions. A naive model can
score 99.8%+ accuracy by never predicting fraud at all, which is useless in production. This
project builds a fraud classifier that is evaluated and tuned specifically for this imbalance,
and packages it behind a simple UI a non-technical reviewer (or interviewer) can click through.

## Dataset

[Kaggle: Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud) —
transactions made by European cardholders over two days in September 2013.

- **284,807** transactions, **492** labeled fraud (**~0.172%**)
- `Time`: seconds elapsed between each transaction and the first transaction in the dataset
- `Amount`: transaction amount
- `V1`-`V28`: principal components obtained via PCA on the original features, which were not
  released for confidentiality reasons — this is why they aren't human-interpretable individually
- `Class`: target, 1 = fraud, 0 = legitimate

The raw CSV is not committed to this repo (it's ~150MB and excluded via `.gitignore`) — download
it from Kaggle and place it at `data/creditcard.csv`. The results in this README were generated
from the real file (verified: 284,807 rows, 492 fraud cases, 0.173% fraud rate).

> `src/make_synthetic_data.py` can regenerate a small synthetic placeholder with the same schema
> if you ever need to smoke-test the pipeline without the real data on hand — just don't confuse
> its output (~30K rows) with the real dataset (284,807 rows).

## Project structure

```
credit_card_fraud/
├── data/                     # creditcard.csv goes here (not committed)
├── notebooks/
│   └── 01_eda.ipynb          # class imbalance, correlation heatmap, Amount/Time by class
├── src/
│   ├── make_synthetic_data.py  # generates placeholder data matching the real schema
│   ├── build_eda_notebook.py   # (re)generates 01_eda.ipynb from source
│   ├── preprocessing.py      # scaling + stratified train/test split
│   └── train.py              # SMOTE vs class-weighting x 3 models, evaluation, model export
├── app/
│   └── streamlit_app.py      # interactive fraud-scoring UI
├── models/                   # best_model.joblib, scaler.joblib, model_metadata.json (generated)
├── reports/
│   ├── figures/               # EDA + ROC/PR curve plots (generated)
│   ├── model_comparison.csv
│   └── model_comparison.md
└── requirements.txt
```

## Approach

1. **EDA** (`notebooks/01_eda.ipynb`): class balance, feature correlations, Amount/Time
   distributions split by class.
2. **Preprocessing** (`src/preprocessing.py`): `V1`-`V28` arrive already PCA-transformed
   (roughly zero-mean/unit-variance), so only `Amount` and `Time` are standardized
   (`StandardScaler`, fit on the training set only). The train/test split is **stratified** on
   `Class` — with fraud at ~0.17%, a plain random split risks leaving the test set with very few
   (or zero) fraud examples, which would make evaluation meaningless.
3. **Imbalance handling** (`src/train.py`): two strategies are implemented and compared head to
   head, not just one assumed to be "correct":
   - **SMOTE** (Synthetic Minority Oversampling) — generates synthetic fraud examples by
     interpolating between existing fraud cases' nearest neighbors, applied to the **training
     set only** (never the test set, to avoid leaking synthetic signal into evaluation).
   - **Class-weighting** — `class_weight='balanced'` for Logistic Regression / Random Forest, and
     `scale_pos_weight = (#legit / #fraud)` for XGBoost, so misclassifying a fraud case costs the
     optimizer proportionally more, without altering the training data itself.
4. **Models**: Logistic Regression (interpretable baseline), Random Forest, and XGBoost — each
   trained once per imbalance strategy (6 combinations total), all evaluated on the same
   untouched, still-imbalanced test set.
5. **Evaluation**: precision, recall, F1, ROC-AUC, and average precision (area under the
   precision-recall curve) — deliberately **not accuracy** (see below).
6. **Model selection**: best combination is chosen by F1 score (tie-broken by average precision),
   then saved with `joblib` alongside the fitted scaler and metadata for the app to load.
7. **App** (`app/streamlit_app.py`): loads the saved model/scaler, and lets a user score either a
   single transaction (manual input, with demo "load a real example" buttons) or a batch CSV
   upload, returning a fraud probability and a risk flag with an adjustable decision threshold.

### Why not accuracy?

With fraud at ~0.17% of transactions, a model that predicts "legitimate" for *every single
transaction* scores **>99.8% accuracy** while catching **zero** fraud — the metric is dominated by
the overwhelming majority class and tells you almost nothing about the thing you actually care
about. This project reports:

- **Precision** — of the transactions flagged as fraud, how many actually were? (controls false
  alarms / analyst workload)
- **Recall** — of the actual fraud cases, how many did the model catch? (controls missed fraud)
- **F1** — harmonic mean of precision and recall, used here as the primary model-selection metric
- **ROC-AUC** — threshold-independent ranking quality, though it can look optimistic under heavy
  imbalance because it's diluted by the huge number of true negatives
- **Average precision (PR-AUC)** — area under the precision-recall curve; more informative than
  ROC-AUC here because it focuses on performance with respect to the rare positive class

## Model comparison

Results on the real dataset (284,807 transactions, 492 fraud, stratified 80/20 split — 57,573 rows
/ ~98 fraud cases held out for testing). Regenerate with `python src/train.py`; output also saved
to `reports/model_comparison.{csv,md}` and `reports/figures/roc_pr_curves.png`.

| Model | Strategy | Precision | Recall | F1 | ROC-AUC | Avg. Precision |
|---|---|---|---|---|---|---|
| **XGBoost** | **class-weighted** ⭐ | 0.883 | 0.847 | **0.865** | 0.965 | 0.875 |
| Random Forest | class-weighted | 0.960 | 0.735 | 0.832 | 0.958 | 0.862 |
| Random Forest | SMOTE | 0.813 | 0.796 | 0.804 | 0.972 | 0.870 |
| XGBoost | SMOTE | 0.731 | 0.888 | 0.802 | 0.979 | 0.877 |
| Logistic Regression | class-weighted | 0.061 | 0.918 | 0.114 | 0.972 | 0.716 |
| Logistic Regression | SMOTE | 0.058 | 0.918 | 0.109 | 0.970 | 0.725 |

⭐ = selected model (by F1, tie-broken by avg. precision), saved to `models/best_model.joblib`

ROC and precision-recall curves for all six combinations: `reports/figures/roc_pr_curves.png`.

### Key observations

- **XGBoost (class-weighted) is the best all-around model**: it catches 85% of fraud while only
  ~12% of its fraud flags are false alarms (88% precision) — the best balance of the six.
- **Class-weighting beat SMOTE for XGBoost and Random Forest** on F1, though SMOTE's ROC-AUC and
  average precision are slightly *higher* across the board — SMOTE tends to produce a model
  that ranks transactions well but needs a different (non-0.5) decision threshold to hit its best
  operating point, whereas class-weighting's default threshold already sits close to a good one.
  This is a good illustration of why threshold tuning matters more than the imbalance-handling
  method in isolation.
- **Logistic Regression has excellent recall (92%) but very poor precision (~6%)** at the default
  0.5 threshold: it correctly ranks fraud as riskier (ROC-AUC 0.97) but, being linear, can't carve
  out a tight decision boundary around the fraud cluster, so it drags a lot of legitimate
  transactions across the 0.5 line with it. It's kept in the comparison as the interpretable
  baseline and to make this exact tradeoff visible.
- **Random Forest (class-weighted) has the highest precision (96%)** of any model — useful if
  minimizing false alarms is the priority — but at the cost of lower recall (73%), missing more
  fraud than XGBoost.
- The **decision threshold matters a lot** under class imbalance — the Streamlit app exposes it
  as a slider rather than hardcoding 0.5, since the "right" threshold is a business decision (see
  below), not a modeling one.

## Business context: false negatives vs. false positives

In fraud detection, the two error types are not equally costly, and the right operating point
depends on whose cost you're minimizing:

- **False negative (missed fraud)**: the bank/issuer typically eats the loss (chargeback
  liability, refund to the cardholder), plus reputational damage and regulatory scrutiny if it
  happens repeatedly. For a single transaction this can range from tens to thousands of dollars,
  and fraud rings often chain many transactions together before detection, compounding the loss.
- **False positive (legitimate transaction flagged as fraud)**: the direct dollar cost is usually
  smaller, but the costs are real and diffuse — a declined purchase, a frustrated customer, an
  analyst's time spent on manual review, and, at scale, customer churn if a card is perceived as
  "unreliable."

Because a missed fraud case is usually far more expensive than a false alarm, fraud models are
typically tuned to **favor recall over precision** relative to a "balanced" classifier — i.e.,
accept more false positives (routed to manual review or step-up authentication) in exchange for
catching more true fraud. This is exactly why the app exposes the decision threshold as an
adjustable control instead of a fixed 0.5 cutoff: the optimal threshold is a cost-based business
decision (weighing the average cost of a missed fraud against the average cost of a false alarm
and the team's manual-review capacity), not a fixed property of the model.

## How to run locally

```bash
# 1. Clone/enter the project, then install dependencies
pip install -r requirements.txt

# 2. Get the data
# Download creditcard.csv from https://www.kaggle.com/mlg-ulb/creditcardfraud
# and place it at data/creditcard.csv
# (or run `python src/make_synthetic_data.py` to generate a placeholder for a quick pipeline test)

# 3. Run the EDA notebook (optional, for exploration)
jupyter notebook notebooks/01_eda.ipynb

# 4. Preprocess (optional standalone check — train.py runs this internally too)
python src/preprocessing.py

# 5. Train and compare models — writes models/best_model.joblib, models/scaler.joblib,
#    models/model_metadata.json, and reports/model_comparison.{csv,md}
python src/train.py

# 6. Launch the app
streamlit run app/streamlit_app.py
```

The app only needs the contents of `models/` (produced by step 5) and the packages in
`requirements.txt` to run — it does not require the raw dataset, except for its optional "load a
real example" demo buttons.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn (SMOTE), matplotlib, seaborn,
Streamlit, joblib.
