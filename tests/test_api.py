"""A tiny test: does the API answer with sensible values?
Run with: uv run pytest
"""
from fastapi.testclient import TestClient
from api.main import app
client = TestClient(app)

example = {
"person_age": 30, "person_income": 55000, "person_home_ownership":
"RENT",
"person_emp_length": 5, "loan_intent": "EDUCATION", "loan_grade": "B",
"loan_amnt": 10000, "cb_person_default_on_file": "N",
"cb_person_cred_hist_length": 6,
}

def test_health():
    assert client.get("/").json() == {"status": "ok"}

def test_predict():
    result = client.post("/predict", json=example).json()
    assert 0 <= result["default_probability"] <= 1
    assert 0 < result["suggested_interest_rate"] < 30

