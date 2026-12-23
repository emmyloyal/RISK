import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = "loan_eligibility_model.pkl"
SCALER_PATH = "loan_scaler.pkl"


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


st.set_page_config(page_title="Credit Risk Prediction", page_icon="C", layout="wide")
st.title("Credit Risk Prediction")
st.markdown(
    "Enter applicant information to estimate whether the account is likely "
    "to repay or default in the next month."
)

try:
    model, scaler = load_artifacts()
except FileNotFoundError:
    st.error(
        "Model files were not found. Run the notebook first to create "
        "`loan_eligibility_model.pkl` and `loan_scaler.pkl`."
    )
    st.stop()

st.markdown("### Applicant Information")
limit_bal = st.number_input("Credit Limit", min_value=0.0, step=10000.0)
sex = st.selectbox("Sex", ["Male", "Female"])
education = st.selectbox(
    "Education Level",
    ["Graduate School", "University", "High School", "Others"],
)
marriage = st.selectbox("Marital Status", ["Married", "Single", "Others"])
age = st.number_input("Age", min_value=18, max_value=100, value=30)

st.markdown("### Payment History")
pay_values = {}
month_names = [
    "Last Month",
    "Two Months Ago",
    "Three Months Ago",
    "Four Months Ago",
    "Five Months Ago",
    "Six Months Ago",
]
pay_columns = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

pay_columns_form = st.columns(3)
for index, (column, month_name) in enumerate(zip(pay_columns, month_names)):
    with pay_columns_form[index % 3]:
        pay_values[column] = st.number_input(
            f"Repayment Status ({month_name})",
            min_value=-2,
            max_value=8,
            value=0,
        )

st.markdown("### Bill and Payment Amounts")
bill_values = {}
payment_values = {}
amount_columns = st.columns(2)

with amount_columns[0]:
    for month in range(1, 7):
        bill_values[f"BILL_AMT{month}"] = st.number_input(
            f"Bill Amount (Month {month})",
            min_value=0.0,
            step=1000.0,
        )

with amount_columns[1]:
    for month in range(1, 7):
        payment_values[f"PAY_AMT{month}"] = st.number_input(
            f"Payment Amount (Month {month})",
            min_value=0.0,
            step=1000.0,
        )

sex_value = 1 if sex == "Male" else 2
education_value = {
    "Graduate School": 1,
    "University": 2,
    "High School": 3,
    "Others": 4,
}[education]
marriage_value = {"Married": 1, "Single": 2, "Others": 3}[marriage]

features = {
    "LIMIT_BAL": limit_bal,
    "SEX": sex_value,
    "EDUCATION": education_value,
    "MARRIAGE": marriage_value,
    "AGE": age,
    **pay_values,
    **bill_values,
    **payment_values,
}

if st.button("Predict Credit Risk", use_container_width=True):
    applicant = pd.DataFrame([features])
    applicant_scaled = scaler.transform(applicant)
    prediction = model.predict(applicant_scaled)[0]

    if prediction == 1:
        st.error("Prediction: Likely to default")
    else:
        st.success("Prediction: Likely to repay")
