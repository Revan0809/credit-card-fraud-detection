"""Trains and compares fraud-detection models.

Compares 3 classifiers (Logistic Regression, Random Forest, XGBoost) x 2 class-imbalance
strategies (SMOTE oversampling, class-weighting) = 6 model/strategy combinations, all
evaluated on the *original* (untouched, still-imbalanced) test set — resampling is only
ever applied to the training data, never the test data, to avoid leaking synthetic
signal into evaluation.

Why not accuracy: with ~0.17% fraud, predicting "legitimate" for every transaction
scores ~99.8% accuracy while catching zero fraud. Instead we report precision, recall,
F1, ROC-AUC, and average precision (area under the precision-recall curve), which is the
more informative summary statistic under heavy class imbalance since it focuses on the
minority (fraud) class rather than being dominated by true negatives.

The best combination (selected by F1 at a 0.5 threshold, tie-broken by average precision)
is refit on the full training set and saved to models/ for the Streamlit app.
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    RocCurveDisplay,
    PrecisionRecallDisplay,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from preprocessing import FEATURE_COLUMNS, load_and_prepare

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
RANDOM_STATE = 42


def build_models(scale_pos_weight: float):
    """Returns {name: {"weighted": estimator, "unweighted": estimator}}.
    "unweighted" estimators are used with SMOTE-resampled data; "weighted" estimators
    use class_weight='balanced' (or XGBoost's scale_pos_weight) on the original data."""
    return {
        "Logistic Regression": {
            "unweighted": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            "weighted": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, class_weight="balanced"),
        },
        "Random Forest": {
            "unweighted": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
            "weighted": RandomForestClassifier(
                n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1, class_weight="balanced"
            ),
        },
        "XGBoost": {
            "unweighted": XGBClassifier(
                random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1
            ),
            "weighted": XGBClassifier(
                random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1, scale_pos_weight=scale_pos_weight
            ),
        },
    }


def evaluate(name: str, strategy: str, model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "model": name,
        "strategy": strategy,
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "avg_precision": average_precision_score(y_test, y_proba),
    }


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, scaler = load_and_prepare()
    n_neg, n_pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos_weight = n_neg / n_pos
    print(f"Train fraud rate: {y_train.mean()*100:.4f}% | scale_pos_weight={scale_pos_weight:.1f}")

    print("Applying SMOTE to training data only...")
    X_train_sm, y_train_sm = SMOTE(random_state=RANDOM_STATE).fit_resample(X_train, y_train)
    print(f"SMOTE-resampled train shape: {X_train_sm.shape}, "
          f"class balance: {y_train_sm.value_counts(normalize=True).to_dict()}")

    models = build_models(scale_pos_weight)

    results = []
    fitted = {}  # (name, strategy) -> fitted estimator
    for name, variants in models.items():
        # SMOTE strategy: unweighted estimator trained on resampled data
        print(f"Training {name} [SMOTE]...")
        m_smote = variants["unweighted"]
        m_smote.fit(X_train_sm, y_train_sm)
        results.append(evaluate(name, "SMOTE", m_smote, X_test, y_test))
        fitted[(name, "SMOTE")] = m_smote

        # Class-weighting strategy: weighted estimator trained on original data
        print(f"Training {name} [class-weighted]...")
        m_weighted = variants["weighted"]
        m_weighted.fit(X_train, y_train)
        results.append(evaluate(name, "class-weighted", m_weighted, X_test, y_test))
        fitted[(name, "class-weighted")] = m_weighted

    results_df = pd.DataFrame(results).sort_values(["f1", "avg_precision"], ascending=False).reset_index(drop=True)
    print("\n=== Model comparison (sorted by F1) ===")
    print(results_df.to_string(index=False))

    reports_dir = ROOT / "reports"
    results_df.to_csv(reports_dir / "model_comparison.csv", index=False)
    with open(reports_dir / "model_comparison.md", "w") as f:
        f.write("# Model Comparison\n\n")
        f.write(results_df.round(4).to_markdown(index=False))
        f.write("\n")

    # --- ROC and Precision-Recall curves for all 6 combinations ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for (name, strategy), model in fitted.items():
        label = f"{name} ({strategy})"
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=label, ax=axes[0])
        PrecisionRecallDisplay.from_estimator(model, X_test, y_test, name=label, ax=axes[1])
    axes[0].set_title("ROC curves")
    axes[1].set_title("Precision-Recall curves")
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "roc_pr_curves.png", dpi=150)
    plt.close(fig)
    print(f"Saved ROC/PR curve comparison to {FIG_DIR / 'roc_pr_curves.png'}")

    # --- Pick and persist the best model ---
    best_row = results_df.iloc[0]
    best_name, best_strategy = best_row["model"], best_row["strategy"]
    best_model = fitted[(best_name, best_strategy)]
    print(f"\nBest combination: {best_name} [{best_strategy}] "
          f"(F1={best_row['f1']:.4f}, ROC-AUC={best_row['roc_auc']:.4f}, "
          f"AvgPrecision={best_row['avg_precision']:.4f})")

    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    metadata = {
        "model_name": best_name,
        "strategy": best_strategy,
        "feature_columns": FEATURE_COLUMNS,
        "metrics": {k: float(v) for k, v in best_row.drop(["model", "strategy"]).items()},
        "decision_threshold": 0.5,
    }
    with open(MODELS_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved best model, scaler, and metadata to {MODELS_DIR}")


if __name__ == "__main__":
    main()
