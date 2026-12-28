import joblib
import pandas as pd
import streamlit as st

saved = joblib.load("model.pkl")
st.title("Customer Churn Predictor")
file = st.file_uploader("Upload customer CSV", type="csv")

if file:
    data = pd.read_csv(file)
    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"], errors="coerce").fillna(0)
    X = data.drop(columns=["customerID", "Churn"], errors="ignore")
    data["risk_%"] = (saved["model"].predict_proba(X)[:, 1] * 100).round(1)
    k = max(1, int(saved["share"] * len(data)))
    top = data.sort_values("risk_%", ascending=False).head(k)
    top["action"] = "Send retention offer"
    st.write(f"Customers to contact: {k}")
    st.dataframe(top[["customerID", "risk_%", "Contract", "action"]])
    st.download_button("Download list", top.to_csv(index=False),
                       "risky_customers.csv")