"""Step 1 - clean the raw data and fill missing values with KMeans.
Run with: uv run python src/prepare_data.py
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/credit_risk_dataset.csv")
print("Raw shape:", df.shape)

# 1. Remove duplicates and impossible values (age 144, 123 years employed)
df = df.drop_duplicates()
df = df[df["person_age"] <= 100]
df = df[(df["person_emp_length"] <= 60) | (df["person_emp_length"].isna())]

# 2. KMeans imputation of person_emp_length
# Idea: group similar people, then fill the gap with the median of their group
X = df[["person_age", "cb_person_cred_hist_length"]].copy()
X["log_income"] = np.log(df["person_income"])
X = X.join(pd.get_dummies(df["person_home_ownership"], dtype=float))
X_scaled = StandardScaler().fit_transform(X)
kmeans = KMeans(n_clusters=6, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(X_scaled)
cluster_median = df.groupby("cluster")["person_emp_length"].transform("median")
print("Missing employment length before:",
df["person_emp_length"].isna().sum())
df["person_emp_length"] = df["person_emp_length"].fillna(cluster_median)
print("Missing employment length after: ",
df["person_emp_length"].isna().sum())
df = df.drop(columns="cluster")

# 3. Save. loan_int_rate still has NaNs: it is a TARGET, we never impute a target
df.to_csv("data/clean.csv", index=False)
print("Clean shape:", df.shape, "-> saved to data/clean.csv")
