"""Step 3 - the backend: a FastAPI app that serves both models.
Run with: uv run uvicorn api.main:app --reload
Docs at: http://localhost:8000/docs
"""
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="LoanDesk API")

# load the models ONCE, when the server starts
classifier = joblib.load("models/classifier.joblib")
regressor = joblib.load("models/regressor.joblib")

class LoanApplication(BaseModel):
	"""The data the frontend must send. FastAPI checks the types for us."""
	person_age: int
	person_income: float
	person_home_ownership: str # RENT, OWN, MORTGAGE, OTHER
	person_emp_length: float
	loan_intent: str # EDUCATION, MEDICAL, VENTURE, PERSONAL, ...
	loan_grade: str # A to G
	loan_amnt: float
	cb_person_default_on_file: str # Y or N
	cb_person_cred_hist_length: int

@app.get("/")
def health():
	return {"status": "ok"}

@app.post("/predict")
def predict(application: LoanApplication):
	# 1. JSON -> one-row DataFrame (what the sklearn pipeline expects)
	row = pd.DataFrame([application.model_dump()])
	row["loan_percent_income"] = row["loan_amnt"] / row["person_income"]

	# 2. two predictions from two models
	default_probability = float(classifier.predict_proba(row)[0, 1])
	interest_rate = float(regressor.predict(row)[0])

	# 3. a simple business rule on top of the probability
	if default_probability < 0.2:
		risk_level = "low"
	elif default_probability < 0.5:
		risk_level = "medium"
	else:
		risk_level = "high"
	return {"default_probability": round(default_probability, 3),
		"risk_level": risk_level,
		"suggested_interest_rate": round(interest_rate, 2)}

