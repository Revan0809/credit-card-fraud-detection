"""Streamlit app for the Credit Card Fraud Detection model.

Run with:  streamlit run app/streamlit_app.py
Standalone: only needs models/best_model.joblib, models/scaler.joblib,
models/model_metadata.json (produced by src/train.py) plus the packages in
requirements.txt — it does not need the raw dataset to be present, except for
the optional "load a random sample transaction" demo buttons.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "creditcard.csv"

V_COLUMNS = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS = V_COLUMNS + ["Amount", "Time"]

st.set_page_config(page_title="Credit Card Fraud Detector", page_icon="💳", layout="wide")


@st.cache_resource
def load_artifacts():
    model_path = MODELS_DIR / "best_model.joblib"
    scaler_path = MODELS_DIR / "scaler.joblib"
    meta_path = MODELS_DIR / "model_metadata.json"
    if not (model_path.exists() and scaler_path.exists() and meta_path.exists()):
        return None, None, None
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    metadata = json.loads(meta_path.read_text())
    return model, scaler, metadata


@st.cache_data
def load_sample_transactions():
    """Loads a few example rows from the raw dataset for the demo 'load sample' buttons.
    Returns None if the raw dataset isn't available locally (not required for the app to run)."""
    if not DATA_PATH.exists():
        return None
    df = pd.read_csv(DATA_PATH)
    fraud_samples = df[df["Class"] == 1].sample(min(5, (df["Class"] == 1).sum()), random_state=1)
    legit_samples = df[df["Class"] == 0].sample(5, random_state=1)
    return {"fraud": fraud_samples, "legit": legit_samples}


def predict(model, scaler, row: dict, threshold: float):
    df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    df[["Amount", "Time"]] = scaler.transform(df[["Amount", "Time"]])
    proba = float(model.predict_proba(df)[:, 1][0])
    return proba, proba >= threshold


def score_batch(model, scaler, df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Uploaded CSV is missing required columns: {missing}")
    X = df[FEATURE_COLUMNS].copy()
    X[["Amount", "Time"]] = scaler.transform(X[["Amount", "Time"]])
    proba = model.predict_proba(X)[:, 1]
    out = df.copy()
    out["fraud_probability"] = proba
    out["risk_flag"] = np.where(proba >= threshold, "FRAUD RISK", "legitimate")
    return out.sort_values("fraud_probability", ascending=False)


def risk_badge(prob: float, flagged: bool):
    if flagged:
        st.error(f"HIGH RISK — flagged as likely fraud ({prob:.2%} probability)", icon="🚨")
    elif prob >= 0.2:
        st.warning(f"ELEVATED RISK — below threshold but worth a second look ({prob:.2%} probability)", icon="⚠️")
    else:
        st.success(f"LOW RISK — looks legitimate ({prob:.2%} probability)", icon="✅")


def main():
    st.title("💳 Credit Card Fraud Detection")
    st.caption(
        "Enter a transaction's features (or upload a batch of transactions) to get a fraud "
        "probability and risk flag from the trained model."
    )

    model, scaler, metadata = load_artifacts()
    if model is None:
        st.error(
            "No trained model found in `models/`. Run `python src/train.py` from the project "
            "root first — it produces `best_model.joblib`, `scaler.joblib`, and "
            "`model_metadata.json`, which this app needs."
        )
        st.stop()

    with st.sidebar:
        st.header("Model info")
        st.write(f"**Model:** {metadata['model_name']}")
        st.write(f"**Imbalance strategy:** {metadata['strategy']}")
        m = metadata["metrics"]
        st.metric("F1 (test set)", f"{m['f1']:.3f}")
        st.metric("ROC-AUC (test set)", f"{m['roc_auc']:.3f}")
        st.metric("Avg. Precision (test set)", f"{m['avg_precision']:.3f}")
        st.caption(
            "These metrics come from `reports/model_comparison.md`. Accuracy isn't shown "
            "because fraud is ~0.17% of transactions — a model predicting 'legitimate' every "
            "time would score >99.8% accuracy while catching zero fraud."
        )
        st.divider()
        threshold = st.slider(
            "Decision threshold",
            min_value=0.0, max_value=1.0,
            value=float(metadata.get("decision_threshold", 0.5)), step=0.01,
            help="Probability above which a transaction is flagged as fraud. Lower it to catch "
                 "more fraud at the cost of more false alarms; raise it to reduce false alarms "
                 "at the cost of missing more fraud.",
        )

    tab_single, tab_batch = st.tabs(["🔍 Single Transaction", "📂 Batch Upload (CSV)"])

    # ---------------- Single transaction ----------------
    with tab_single:
        samples = load_sample_transactions()

        if "form_values" not in st.session_state:
            st.session_state.form_values = {c: 0.0 for c in V_COLUMNS}
            st.session_state.form_values["Amount"] = 50.0
            st.session_state.form_values["Time"] = 50000.0

        if samples is not None:
            st.write("**Demo shortcuts** (loads a real example from the dataset currently in `data/`):")
            c1, c2, c3 = st.columns([1, 1, 3])
            if c1.button("Load a fraud example"):
                row = samples["fraud"].sample(1).iloc[0]
                st.session_state.form_values = {c: float(row[c]) for c in FEATURE_COLUMNS}
            if c2.button("Load a legitimate example"):
                row = samples["legit"].sample(1).iloc[0]
                st.session_state.form_values = {c: float(row[c]) for c in FEATURE_COLUMNS}

        col_left, col_right = st.columns([1, 2])
        with col_left:
            st.subheader("Transaction details")
            amount = st.number_input(
                "Amount ($)", min_value=0.0, value=float(st.session_state.form_values["Amount"]), step=1.0
            )
            time_val = st.number_input(
                "Time (seconds since first transaction in dataset)",
                min_value=0.0, value=float(st.session_state.form_values["Time"]), step=1.0,
            )

        with col_right:
            st.subheader("PCA features (V1-V28)")
            st.caption(
                "These come from a PCA transformation of the original (confidential) transaction "
                "features, so they aren't human-interpretable individually — use the demo buttons "
                "above to try realistic examples, or paste values from your own PCA-transformed data."
            )
            v_values = {}
            v_cols_ui = st.columns(4)
            for i, col_name in enumerate(V_COLUMNS):
                with v_cols_ui[i % 4]:
                    v_values[col_name] = st.number_input(
                        col_name,
                        value=float(st.session_state.form_values.get(col_name, 0.0)),
                        step=0.1, format="%.4f", key=f"input_{col_name}",
                    )

        st.divider()
        if st.button("Predict fraud risk", type="primary"):
            row = {**v_values, "Amount": amount, "Time": time_val}
            proba, flagged = predict(model, scaler, row, threshold)
            m1, m2 = st.columns([1, 2])
            with m1:
                st.metric("Fraud probability", f"{proba:.2%}")
            with m2:
                risk_badge(proba, flagged)
            st.progress(min(max(proba, 0.0), 1.0))

    # ---------------- Batch upload ----------------
    with tab_batch:
        st.write(
            "Upload a CSV with columns `Time, V1, V2, ..., V28, Amount` (an optional `Class` "
            "column is ignored for scoring). Each row is scored independently."
        )
        uploaded = st.file_uploader("Upload transactions CSV", type=["csv"])
        if uploaded is not None:
            try:
                input_df = pd.read_csv(uploaded)
                scored = score_batch(model, scaler, input_df, threshold)
            except Exception as e:
                st.error(f"Couldn't score this file: {e}")
            else:
                n_flagged = int((scored["risk_flag"] == "FRAUD RISK").sum())
                c1, c2, c3 = st.columns(3)
                c1.metric("Transactions scored", len(scored))
                c2.metric("Flagged as fraud risk", n_flagged)
                c3.metric("Flag rate", f"{n_flagged / len(scored):.2%}" if len(scored) else "0%")

                st.dataframe(
                    scored.style.apply(
                        lambda r: ["background-color: #fddede" if r["risk_flag"] == "FRAUD RISK" else ""]
                        * len(r), axis=1
                    ),
                    use_container_width=True, height=420,
                )
                st.download_button(
                    "Download scored CSV",
                    data=scored.to_csv(index=False).encode("utf-8"),
                    file_name="scored_transactions.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()
