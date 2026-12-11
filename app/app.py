"""
app.py  -  Fraud Detection web app (Streamlit)
Digital Payment Fraud Detection | Author: Sharmistha Mazumdar

PURPOSE
    Step 6 of the pipeline: deployment. A trained model is only useful when
    someone can use it. This app lets a fraud analyst score a single
    transaction or a whole CSV file of transactions in the browser.

HOW TO RUN (from the project folder, venv active, after train_model.py):
    streamlit run app/app.py
    -> opens http://localhost:8501 in your browser. Stop with Ctrl + C.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILES = {
    "Leak-free model (recommended)": ROOT / "models" / "fraud_model_xgb_leak_free.joblib",
    "Full model (uses balance columns)": ROOT / "models" / "fraud_model_xgb_full.joblib",
}

st.set_page_config(page_title="Payment Fraud Detector", page_icon="🛡️", layout="centered")


@st.cache_resource            # load each model once, not on every click
def load_bundle(path: Path) -> dict:
    return joblib.load(path)


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Recreate EXACTLY the features used in training (same code = no training/serving skew)."""
    f = pd.DataFrame(index=raw.index)
    f["amount"] = raw["amount"].astype(float)
    f["log_amount"] = np.log1p(f["amount"])
    f["hour_of_day"] = raw["hour_of_day"].astype(int)
    f["is_night"] = (f["hour_of_day"] <= 5).astype(int)
    f["is_transfer"] = (raw["transaction_type"].str.upper() == "TRANSFER").astype(int)
    f["amount_is_round"] = (f["amount"] % 1000 == 0).astype(int)
    for col in ["sender_balance_before", "sender_balance_after",
                "receiver_balance_before", "receiver_balance_after"]:
        f[col] = raw[col].astype(float) if col in raw else 0.0
    f["sender_balance_error"] = (f["sender_balance_after"] + f["amount"] - f["sender_balance_before"]).round(2)
    f["receiver_balance_error"] = (f["receiver_balance_before"] + f["amount"] - f["receiver_balance_after"]).round(2)
    f["sender_account_emptied"] = ((f["sender_balance_before"] > 0) & (f["sender_balance_after"] == 0)).astype(int)
    return f


# ---------------------------------------------------------------- sidebar
st.sidebar.header("Model")
choice = st.sidebar.radio("Which model?", list(MODEL_FILES))
if not MODEL_FILES[choice].exists():
    st.error("Model file not found. Run `python src/train_model.py` first.")
    st.stop()
bundle = load_bundle(MODEL_FILES[choice])
model, features, threshold = bundle["model"], bundle["features"], bundle["threshold"]
uses_balances = bundle["feature_set"] == "full"

m = bundle["test_metrics"]
st.sidebar.markdown("**Test-set performance**")
st.sidebar.metric("Recall (frauds caught)", f"{m['recall']:.1%}")
st.sidebar.metric("Precision (alerts that are real)", f"{m['precision']:.1%}")
st.sidebar.metric("PR-AUC", f"{m['pr_auc']:.3f}")
st.sidebar.caption(f"Decision threshold: {threshold:.3f} (tuned on validation data)")
if uses_balances:
    st.sidebar.warning("This model uses balance columns that the dataset authors flag "
                       "as leaky. Its scores look near-perfect but would not hold in production.")

# ---------------------------------------------------------------- main
st.title("🛡️ Payment Fraud Detector")
st.write("Score mobile-money transactions with a machine learning model trained on "
         "6.3 million PaySim transactions. Fraud only occurs in **TRANSFER** and **CASH_OUT**.")

tab_single, tab_batch = st.tabs(["Check one transaction", "Score a CSV file"])

with tab_single:
    c1, c2 = st.columns(2)
    tx_type = c1.selectbox("Transaction type", ["TRANSFER", "CASH_OUT"])
    amount = c2.number_input("Amount", min_value=0.0, value=250000.0, step=1000.0, format="%.2f")
    hour = st.slider("Hour of day (0 = midnight)", 0, 23, 2)

    balances = {}
    if uses_balances:
        st.markdown("**Balances** (needed by the full model)")
        b1, b2 = st.columns(2)
        balances["sender_balance_before"] = b1.number_input("Sender balance before", 0.0, value=amount)
        balances["sender_balance_after"] = b2.number_input("Sender balance after", 0.0, value=0.0)
        balances["receiver_balance_before"] = b1.number_input("Receiver balance before", 0.0, value=0.0)
        balances["receiver_balance_after"] = b2.number_input("Receiver balance after", 0.0, value=0.0)

    if st.button("Check transaction", type="primary"):
        row = pd.DataFrame([{"transaction_type": tx_type, "amount": amount,
                             "hour_of_day": hour, **balances}])
        prob = float(model.predict_proba(build_features(row)[features].values)[0, 1])
        st.progress(min(prob, 1.0), text=f"Fraud probability: {prob:.1%}")
        if prob >= threshold:
            st.error(f"🚨 FLAG FOR REVIEW: probability {prob:.1%} is above the threshold {threshold:.1%}.")
        else:
            st.success(f"✅ Looks genuine: probability {prob:.1%} is below the threshold {threshold:.1%}.")
        with st.expander("Features sent to the model"):
            st.dataframe(build_features(row)[features])

with tab_batch:
    st.write("Upload a CSV with columns `transaction_type`, `amount`, `hour_of_day` "
             "(plus the four balance columns for the full model).")
    file = st.file_uploader("CSV file", type="csv")
    if file is not None:
        data = pd.read_csv(file)
        data = data[data["transaction_type"].str.upper().isin(["TRANSFER", "CASH_OUT"])]
        data["fraud_probability"] = model.predict_proba(build_features(data)[features].values)[:, 1]
        data["flagged"] = data["fraud_probability"] >= threshold
        st.metric("Transactions flagged", f"{int(data['flagged'].sum()):,} of {len(data):,}")
        st.dataframe(data.sort_values("fraud_probability", ascending=False).head(200))
        st.download_button("Download scored file", data.to_csv(index=False),
                           "scored_transactions.csv", "text/csv")
