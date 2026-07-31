"""Data loading and preprocessing for the credit card fraud dataset.

V1-V28 arrive already PCA-transformed (roughly zero-mean, unit-variance) so they
are left as-is. Amount and Time are raw and on very different scales, so they are
standardized. The train/test split is stratified on Class: with fraud at ~0.17%
of the data, a plain random split risks leaving the test set with very few (or in
small samples, zero) fraud examples, which would make evaluation meaningless.
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "creditcard.csv"
SCALER_PATH = Path(__file__).resolve().parent.parent / "models" / "scaler.joblib"

FEATURE_COLUMNS = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]
TARGET_COLUMN = "Class"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    return df


def scale_amount_time(df: pd.DataFrame, scaler: StandardScaler | None = None, fit: bool = True):
    """Standardizes the Amount and Time columns in place (on a copy) and returns
    (scaled_df, fitted_scaler). Pass a previously-fit scaler with fit=False to
    transform new data (e.g. at inference time) using training-set statistics."""
    df = df.copy()
    if scaler is None:
        scaler = StandardScaler()
    if fit:
        df[["Amount", "Time"]] = scaler.fit_transform(df[["Amount", "Time"]])
    else:
        df[["Amount", "Time"]] = scaler.transform(df[["Amount", "Time"]])
    return df, scaler


def stratified_split(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def load_and_prepare(path: Path = DATA_PATH, test_size: float = 0.2, random_state: int = 42):
    """Full pipeline: load -> scale Amount/Time (fit on train only) -> stratified split.
    Returns X_train, X_test, y_train, y_test, fitted_scaler."""
    df = load_data(path)
    X_train, X_test, y_train, y_test = stratified_split(df, test_size=test_size, random_state=random_state)

    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[["Amount", "Time"]] = scaler.fit_transform(X_train[["Amount", "Time"]])
    X_test[["Amount", "Time"]] = scaler.transform(X_test[["Amount", "Time"]])

    return X_train, X_test, y_train, y_test, scaler


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler = load_and_prepare()

    print(f"Train shape: {X_train.shape}, fraud count: {y_train.sum()} ({y_train.mean() * 100:.4f}%)")
    print(f"Test shape:  {X_test.shape}, fraud count: {y_test.sum()} ({y_test.mean() * 100:.4f}%)")

    if y_test.sum() == 0:
        raise RuntimeError("Test set has zero fraud examples — check stratification.")

    SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    print(f"Saved fitted Amount/Time scaler to {SCALER_PATH}")
