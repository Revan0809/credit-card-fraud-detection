"""
Generates a synthetic placeholder dataset that mimics the schema and class
imbalance of the Kaggle "Credit Card Fraud Detection" dataset (Time, V1-V28,
Amount, Class), so the pipeline can be built and smoke-tested before the real
creditcard.csv is downloaded from Kaggle and dropped into data/.

THIS IS NOT REAL DATA. Delete data/creditcard.csv and replace it with the
real Kaggle file, then re-run the pipeline for real results.

Kaggle source: https://www.kaggle.com/mlg-ulb/creditcardfraud
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

N_ROWS = 30_000
FRAUD_RATE = 0.0017  # matches real dataset's ~0.172%


def make_synthetic_creditcard_df(n_rows: int = N_ROWS, fraud_rate: float = FRAUD_RATE) -> pd.DataFrame:
    n_fraud = max(1, int(n_rows * fraud_rate))
    n_legit = n_rows - n_fraud

    time = np.sort(RNG.uniform(0, 172_792, size=n_rows))

    v_cols = [f"V{i}" for i in range(1, 29)]
    legit_v = RNG.normal(loc=0.0, scale=1.0, size=(n_legit, 28))
    # Frauds get a shifted distribution on a few components, with enough overlap
    # that classes aren't trivially/perfectly separable (real fraud data isn't
    # either) — this keeps the model comparison meaningful instead of every
    # model scoring a flat 1.0.
    fraud_v = RNG.normal(loc=0.0, scale=1.0, size=(n_fraud, 28))
    fraud_v[:, :6] += RNG.normal(loc=1.4, scale=1.8, size=(n_fraud, 6))
    fraud_v[:, 6:10] -= RNG.normal(loc=1.1, scale=1.8, size=(n_fraud, 4))
    # A minority of "hard" frauds look almost identical to legitimate traffic.
    hard_mask = RNG.random(n_fraud) < 0.35
    fraud_v[hard_mask] = RNG.normal(loc=0.0, scale=1.0, size=(hard_mask.sum(), 28))

    legit_amount = np.round(RNG.gamma(shape=1.5, scale=40.0, size=n_legit), 2)
    fraud_amount = np.round(RNG.gamma(shape=1.2, scale=120.0, size=n_fraud), 2)

    v_data = np.vstack([legit_v, fraud_v])
    amount = np.concatenate([legit_amount, fraud_amount])
    label = np.concatenate([np.zeros(n_legit, dtype=int), np.ones(n_fraud, dtype=int)])

    df = pd.DataFrame(v_data, columns=v_cols)
    df["Amount"] = amount
    df["Class"] = label
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)  # shuffle
    df.insert(0, "Time", time)
    return df


if __name__ == "__main__":
    df = make_synthetic_creditcard_df()
    out_path = "data/creditcard.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote synthetic placeholder dataset: {out_path}")
    print(df["Class"].value_counts())
