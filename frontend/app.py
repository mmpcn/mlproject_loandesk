"""Step 4 - the frontend: a Streamlit page that talks to the API.
Run with: uv run streamlit run frontend/app.py
"""
import os
import requests
import streamlit as st

# where is the backend? local by default, changed with an environment variable
API_URL = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="LoanDesk", page_icon="🏦")
st.title("🏦 LoanDesk")
st.write("Fill in the application. The API answers two questions: "
         "**how risky is this loan?** and **which interest rate should we offer?**")
col1, col2 = st.columns(2)
result={}

with col1:
    st.subheader("Client")
    age = st.number_input("Age", 18, 100, 30)
    income = st.number_input("Yearly income", 4000, 1000000, 55000, step=1000)
    home = st.selectbox("Home", ["RENT", "MORTGAGE", "OWN", "OTHER"])
    emp_length = st.number_input("Years employed", 0, 60, 5)
    default_on_file = st.selectbox("Defaulted before?", ["N", "Y"])
    cred_hist = st.number_input("Years of credit history", 0, 40, 6)
with col2:
    st.subheader("Loan")
    amount = st.number_input("Loan amount", 500, 35000, 10000, step=500)
    intent = st.selectbox("Purpose", ["EDUCATION", "MEDICAL", "VENTURE",
                                "PERSONAL","DEBTCONSOLIDATION","HOMEIMPROVEMENT"])
    grade = st.selectbox("Loan grade", ["A", "B", "C", "D", "E", "F", "G"])
    if st.button("Evaluate application", type="primary"):
        application = {
            "person_age": age, "person_income": income,
            "person_home_ownership": home, "person_emp_length": emp_length,
            "loan_intent": intent, "loan_grade": grade, "loan_amnt": amount,
            "cb_person_default_on_file": default_on_file,
            "cb_person_cred_hist_length": cred_hist,
        }
        response = requests.post(f"{API_URL}/predict", json=application, timeout=30)
        result = response.json()

    st.divider()
    left, right = st.columns(2)
    left.metric("Probability of default", f"{result['default_probability']:.0%}")
    right.metric("Suggested interest rate", f"{result['suggested_interest_rate']:.2f} %")
    st.progress(result["default_probability"])
    if result["risk_level"] == "low":
        st.success("Low risk: approve.")
    elif result["risk_level"] == "medium":
        st.warning("Medium risk: send to a human reviewer.")
    else:
        st.error("High risk: decline or ask for a guarantee.")
