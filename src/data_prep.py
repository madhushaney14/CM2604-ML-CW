"""
data_prep.py
Loading, cleaning and feature engineering for the Telco Customer Churn dataset.
Every other script imports from here so the same cleaning is applied everywhere.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
FIG_DIR = ROOT / "outputs" / "figures"
RES_DIR = ROOT / "outputs" / "results"
RANDOM_STATE = 42

# Columns whose third level "No internet service" / "No phone service"
# duplicates information already held in InternetService / PhoneService
INTERNET_ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                   "TechSupport", "StreamingTV", "StreamingMovies"]

PROTECTION_ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                     "TechSupport"]

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "NumServices",
                    "NumProtection", "AvgMonthlySpend", "ChargeIncrease"]
# Right-skewed numeric columns that get a log(1 + x) transform before scaling
SKEWED_FEATURES = ["TotalCharges"]
# Engineered columns, so experiments can compare with / without them
ENGINEERED_FEATURES = ["NumServices", "NumProtection", "AvgMonthlySpend",
                       "ChargeIncrease", "TenureGroup", "AutoPayment",
                       "NewMonthToMonth"]
# Sensitive attribute with no predictive value (chi-square p = 0.49):
# excluded from the final model but kept for the fairness audit
SENSITIVE_EXCLUDED = ["gender"]
# Redundant: AvgMonthlySpend correlates r = 1.00 with MonthlyCharges (most
# prices barely change over time). Kept for EDA, excluded from model inputs;
# ChargeIncrease carries the part of it that differs.
REDUNDANT_EXCLUDED = ["AvgMonthlySpend"]
TARGET = "Churn"


def load_raw(path=DATA_PATH):
    """Read the CSV exactly as published."""
    return pd.read_csv(path)


def clean(df):
    """Fix data types and missing values. Returns a new DataFrame."""
    df = df.copy()

    # 1. customerID is a unique identifier, not a predictive attribute
    df = df.drop(columns=["customerID"])

    # 2. TotalCharges is stored as text because 11 rows hold a blank " ".
    #    All 11 have tenure == 0 (brand-new customers not yet billed),
    #    so the correct value is 0 rather than a mean/median guess.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # 3. Duplicates: 22 rows become identical once the ID is removed, but
    #    each has its own customerID, so they are genuine different customers
    #    on identical plans (all 1-month, month-to-month, most without
    #    internet). They are KEPT - deleting real customers would bias the data.

    # 4. Binary target: Yes -> 1 (churned), No -> 0 (stayed)
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def engineer_features(df):
    """Add / simplify features. Returns a new DataFrame."""
    df = df.copy()

    # Collapse "No internet service" -> "No" and "No phone service" -> "No".
    # The information is already captured by InternetService/PhoneService,
    # so keeping it would create perfectly collinear dummy columns.
    for col in INTERNET_ADDONS:
        df[col] = df[col].replace("No internet service", "No")
    df["MultipleLines"] = df["MultipleLines"].replace("No phone service", "No")

    # New feature: how many optional services the customer subscribes to.
    service_cols = ["PhoneService", "MultipleLines"] + INTERNET_ADDONS
    df["NumServices"] = (df[service_cols] == "Yes").sum(axis=1) + \
        (df["InternetService"] != "No").astype(int)

    # New feature: how many protection/support add-ons (0-4). EDA showed
    # customers without security/support churn about twice as often.
    df["NumProtection"] = (df[PROTECTION_ADDONS] == "Yes").sum(axis=1)

    # New feature: average spend per month over the customer's lifetime.
    # Customers with tenure 0 have no history, so use their current charge.
    df["AvgMonthlySpend"] = np.where(df["tenure"] > 0,
                                     df["TotalCharges"] / df["tenure"].clip(lower=1),
                                     df["MonthlyCharges"])

    # New feature: current charge minus lifetime average. Positive values
    # mean the customer now pays more than they used to (a price rise).
    df["ChargeIncrease"] = df["MonthlyCharges"] - df["AvgMonthlySpend"]

    # New feature: tenure bands. Churn falls from 47% in year one to 10%
    # after four years, a step-like pattern bands capture directly.
    df["TenureGroup"] = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 72],
                               labels=["0-12", "13-24", "25-48", "49-72"]
                               ).astype(str)

    # New feature: automatic payment (bank transfer / credit card) vs manual.
    df["AutoPayment"] = np.where(
        df["PaymentMethod"].str.contains("automatic"), "Yes", "No")

    # New interaction feature: month-to-month customers in their first year,
    # the highest-risk group found in the EDA.
    df["NewMonthToMonth"] = np.where(
        (df["Contract"] == "Month-to-month") & (df["tenure"] <= 12), "Yes", "No")

    # SeniorCitizen is coded 0/1 while every other yes/no column is text;
    # make it consistent so it is treated as categorical
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return df


def get_feature_lists(df):
    """Split the columns of df (target excluded) into numeric/categorical."""
    numeric = [c for c in NUMERIC_FEATURES if c in df.columns]
    categorical = [c for c in df.columns if c not in numeric + [TARGET]]
    return numeric, categorical


def select_features(df, engineered=True, drop_sensitive=True):
    """Return the model input columns for an experiment.
    engineered=False gives the original Telco attributes only
    (19 with gender, 18 without)."""
    cols = [c for c in df.columns if c != TARGET]
    if not engineered:
        cols = [c for c in cols if c not in ENGINEERED_FEATURES]
    else:
        cols = [c for c in cols if c not in REDUNDANT_EXCLUDED]
    if drop_sensitive:
        cols = [c for c in cols if c not in SENSITIVE_EXCLUDED]
    return df[cols]


def load_prepared():
    """Convenience: raw -> cleaned -> engineered."""
    return engineer_features(clean(load_raw()))


if __name__ == "__main__":
    raw = load_raw()
    print("Raw shape:", raw.shape)
    print("Blank TotalCharges:", (raw["TotalCharges"].str.strip() == "").sum())
    print("Their tenure values:",
          raw.loc[raw["TotalCharges"].str.strip() == "", "tenure"].unique())
    df = load_prepared()
    print("Prepared shape:", df.shape)
    print(df.dtypes)
