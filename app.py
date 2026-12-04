import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

import credit_utils  # noqa: F401  (needed so joblib can unpickle clean_df)

st.set_page_config(page_title="Credit Default Risk", page_icon="💳", layout="wide")

MODEL_PATH = Path(__file__).parent / "credit_default_model.joblib"


@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)


artifact = load_artifact()
pipe = artifact["pipeline"]
threshold = float(artifact["threshold"])
feature_columns = artifact["feature_columns"]
model_name = artifact.get("model_name", "Model")

# ---------- Example borrowers (for quick demos) ----------
EXAMPLES = {
    "Custom (enter your own)": None,
    "Reliable payer": dict(LIMIT_BAL=200000, SEX=2, EDUCATION=1, MARRIAGE=1, AGE=38,
                           PAY=[-1, -1, -1, -1, -1, -1],
                           BILL=[8000, 7500, 9000, 8200, 7000, 6500],
                           PAYAMT=[8000, 7500, 9000, 8200, 7000, 6500]),
    "Struggling borrower": dict(LIMIT_BAL=50000, SEX=1, EDUCATION=2, MARRIAGE=2, AGE=29,
                                PAY=[2, 2, 2, 3, 2, 2],
                                BILL=[48000, 49500, 47000, 46000, 45000, 44000],
                                PAYAMT=[0, 1500, 0, 1000, 0, 0]),
}

st.title("💳 Credit Default Risk Predictor")
st.caption(
    "DataHarbor Analytics · CS4232 Machine Learning · Predicts whether a borrower is likely "
    "to default on their next repayment so loan officers can intervene early."
)

choice = st.selectbox("Load an example borrower", list(EXAMPLES.keys()))
ex = EXAMPLES[choice] or dict(LIMIT_BAL=100000, SEX=1, EDUCATION=2, MARRIAGE=1, AGE=35,
                              PAY=[0] * 6, BILL=[20000] * 6, PAYAMT=[2000] * 6)

with st.form("borrower_form"):
    st.subheader("Borrower profile")
    c1, c2, c3, c4, c5 = st.columns(5)
    limit_bal = c1.number_input("Credit limit (LIMIT_BAL)", 0, 2_000_000, int(ex["LIMIT_BAL"]), step=5000)
    age = c2.number_input("Age", 18, 100, int(ex["AGE"]))
    sex = c3.selectbox("Sex", [1, 2], index=ex["SEX"] - 1, format_func=lambda v: {1: "Male", 2: "Female"}[v])
    edu = c4.selectbox("Education", [1, 2, 3, 4], index=ex["EDUCATION"] - 1,
                       format_func=lambda v: {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"}[v])
    mar = c5.selectbox("Marital status", [1, 2, 3], index=ex["MARRIAGE"] - 1,
                       format_func=lambda v: {1: "Married", 2: "Single", 3: "Other"}[v])

    st.subheader("Repayment status (last 6 months)")
    st.caption("-2 = no consumption, -1 = paid in full, 0 = revolving credit paid minimum, "
               "1–8 = months of payment delay.")
    months = ["Sep (most recent)", "Aug", "Jul", "Jun", "May", "Apr"]
    pay_cols = st.columns(6)
    pay = [pay_cols[i].number_input(f"PAY · {months[i]}", -2, 8, int(ex["PAY"][i]), key=f"pay{i}")
           for i in range(6)]

    st.subheader("Bill amounts")
    bill_cols = st.columns(6)
    bill = [bill_cols[i].number_input(f"BILL · {months[i]}", -500_000, 2_000_000, int(ex["BILL"][i]),
                                      step=500, key=f"bill{i}") for i in range(6)]

    st.subheader("Payment amounts")
    pa_cols = st.columns(6)
    payamt = [pa_cols[i].number_input(f"PAID · {months[i]}", 0, 2_000_000, int(ex["PAYAMT"][i]),
                                      step=500, key=f"pa{i}") for i in range(6)]

    submitted = st.form_submit_button("Predict default risk", type="primary")

if submitted:
    # Column names match the training data (PAY_0, PAY_2 ... PAY_6; there is no PAY_1)
    values = {"LIMIT_BAL": limit_bal, "SEX": sex, "EDUCATION": edu, "MARRIAGE": mar, "AGE": age,
              "PAY_0": pay[0], "PAY_2": pay[1], "PAY_3": pay[2], "PAY_4": pay[3],
              "PAY_5": pay[4], "PAY_6": pay[5]}
    for i in range(6):
        values[f"BILL_AMT{i+1}"] = bill[i]
        values[f"PAY_AMT{i+1}"] = payamt[i]

    # Align to the exact column order used in training (also tolerates a PAY_1 naming)
    if "PAY_1" in feature_columns and "PAY_1" not in values:
        values["PAY_1"] = values.pop("PAY_0")
    row = pd.DataFrame([values])[feature_columns]

    proba = float(pipe.predict_proba(row)[0, 1])
    is_default = proba >= threshold

    st.divider()
    left, right = st.columns([1, 1])
    with left:
        if is_default:
            st.error("### ⚠️ Predicted class: **DEFAULT (high risk)**")
            st.write("Recommend an early call or repayment-plan conversation with this borrower.")
        else:
            st.success("### ✅ Predicted class: **NO DEFAULT (will pay)**")
            st.write("No early intervention flagged for this borrower.")
    with right:
        st.metric("Probability of default", f"{proba:.1%}")
        st.progress(min(max(proba, 0.0), 1.0))
        st.caption(f"Decision threshold: {threshold:.2f} (tuned to maximise F2 so that "
                   f"defaulters are rarely missed). Probability of paying: {1 - proba:.1%}.")

    with st.expander("Model details"):
        st.write(f"**Model:** {model_name}")
        st.write("**Primary metric:** F2-score on the default class (recall weighted 4× over precision).")
        st.dataframe(row.T.rename(columns={0: "Value"}))
else:
    st.info("Fill in the borrower's details (or load an example) and press **Predict default risk**.")

st.caption("Educational project. Not for real lending decisions without fairness and regulatory review.")
