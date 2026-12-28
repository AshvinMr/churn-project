import joblib
import pandas as pd
import shap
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

    prep, clf = saved["model"][0], saved["model"][-1]

    def dense(d):
        t = prep.transform(d)
        return t.toarray() if hasattr(t, "toarray") else t

    explainer = shap.LinearExplainer(clf, dense(saved["background"]))
    names = [n.split("__")[1].split("_")[0]
             for n in prep.get_feature_names_out()]
    effect = pd.DataFrame(explainer.shap_values(dense(X.loc[top.index])),
                          columns=names, index=top.index)
    effect = effect.T.groupby(level=0).sum().T
    top["main_reason"] = [f"{c}: {X.loc[i, c]}"
                          for i, c in effect.idxmax(axis=1).items()]

    st.write(f"Customers to contact: {k}")
    st.dataframe(top[["customerID", "risk_%", "Contract",
                      "main_reason", "action"]])
    st.download_button("Download list", top.to_csv(index=False),
                       "risky_customers.csv")
