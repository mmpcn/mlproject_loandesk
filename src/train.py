"""Step 2 - train two models and track every experiment with MLflow.
Model 1 (classification): will the client default? target = loan_status
Model 2 (regression): which interest rate to offer? target =
loan_int_rate
Run with: uv run python src/train.py
"""
import os
import joblib
import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (f1_score, mean_absolute_error, precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUM_COLS = ["person_age", "person_income", "person_emp_length", "loan_amnt",
"loan_percent_income", "cb_person_cred_hist_length"]
CAT_COLS = ["person_home_ownership", "loan_intent", "loan_grade",
"cb_person_default_on_file"]
FEATURES = NUM_COLS + CAT_COLS

df = pd.read_csv("data/clean.csv")
os.makedirs("models", exist_ok=True)
mlflow.set_experiment("loandesk")

def make_pipeline(model):
    """Same preprocessing for every model: scale numbers, one-hot
    categories."""
    preprocess = ColumnTransformer([ ("num", StandardScaler(), NUM_COLS), ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS), ])
    return Pipeline([("preprocess", preprocess), ("model", model)])

# ---------------------------------------------------------------
# MODEL 1 - classification (imbalanced: only ~22% defaults)
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
df[FEATURES], df["loan_status"], test_size=0.2,
stratify=df["loan_status"], random_state=42)
classifiers = {
"logistic_regression": (
LogisticRegression(max_iter=1000),
{"model__C": [0.1, 1, 10],
"model__class_weight": [None, "balanced"]}),
"random_forest": (
RandomForestClassifier(n_estimators=100, random_state=42),
{"model__max_depth": [8, 12],
"model__class_weight": [None, "balanced", {0: 1, 1: 2}]}),
"gradient_boosting": (
HistGradientBoostingClassifier(random_state=42),
{"model__learning_rate": [0.05, 0.1],
"model__class_weight": [None, "balanced", {0: 1, 1: 2}]}),
}

best_f1, best_classifier = 0, None
for name, (model, grid) in classifiers.items():
    with mlflow.start_run(run_name=name):
        search = GridSearchCV(make_pipeline(model), grid, cv=3, scoring="f1")
        search.fit(X_train, y_train)
        pred = search.predict(X_test)
        proba = search.predict_proba(X_test)[:, 1]
        metrics = {"f1": f1_score(y_test, pred),
                    "recall": recall_score(y_test, pred),
                    "precision": precision_score(y_test, pred),
                    "roc_auc": roc_auc_score(y_test, proba)}
        mlflow.set_tag("task", "classification")
        mlflow.log_params(search.best_params_)
        mlflow.log_metrics(metrics)
        print(name, search.best_params_, {k: round(v, 3) for k, v in metrics.items()})

        if metrics["f1"] > best_f1:
            best_f1, best_classifier = metrics["f1"], search.best_estimator_

joblib.dump(best_classifier, "models/classifier.joblib")
print("Best classifier saved, F1 =", round(best_f1, 3))


# ---------------------------------------------------------------
# MODEL 2 - regression (only rows where the interest rate is known)
# ---------------------------------------------------------------
df_rate = df.dropna(subset=["loan_int_rate"])
X_train, X_test, y_train, y_test = train_test_split( df_rate[FEATURES], df_rate["loan_int_rate"], test_size=0.2, random_state=42)
regressors = {
    "linear_regression": LinearRegression(),
    "random_forest_regressor": RandomForestRegressor(
    n_estimators=100, max_depth=10, random_state=42),
}

best_mae, best_regressor = 999, None
for name, model in regressors.items():
    with mlflow.start_run(run_name=name):
        pipe = make_pipeline(model).fit(X_train, y_train)
        pred = pipe.predict(X_test)
        metrics = {"mae": mean_absolute_error(y_test, pred),
                    "r2": r2_score(y_test, pred)}
        mlflow.set_tag("task", "regression")
        mlflow.log_metrics(metrics)
        print(name, {k: round(v, 3) for k, v in metrics.items()})       

        if metrics["mae"] < best_mae:
            best_mae, best_regressor = metrics["mae"], pipe

joblib.dump(best_regressor, "models/regressor.joblib")
print("Best regressor saved, MAE =", round(best_mae, 3))
