"""Week 1 Task: Python for Machine Learning & Data Preprocessing.

Generates a messy sample dataset (employee/customer-style records), then cleans
and preprocesses it step by step with Pandas and NumPy. Each step prints a
log line and is recorded in preprocessing_log.json for the report.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
log = []


def record(step, detail):
    log.append({"step": step, "detail": detail})
    print(f"[{step}] {detail}")


# ---------------------------------------------------------------- 1. Create raw data
n = 500
df = pd.DataFrame({
    "customer_id": np.arange(1, n + 1),
    "age": rng.normal(38, 12, n).round(),
    "gender": rng.choice(["Male", "Female", "male", "FEMALE", "M", "F"], n),
    "city": rng.choice(["Delhi", "Mumbai", "Amritsar", "Pune", "delhi ", " Mumbai"], n),
    "annual_income": rng.normal(55000, 18000, n).round(2),
    "spending_score": rng.integers(1, 101, n).astype(float),
    "membership": rng.choice(["Basic", "Silver", "Gold", "Platinum"], n, p=[.4, .3, .2, .1]),
    "signup_date": pd.to_datetime("2021-01-01") + pd.to_timedelta(rng.integers(0, 1400, n), unit="D"),
})
df["signup_date"] = df["signup_date"].dt.strftime("%Y-%m-%d")

# inject mess: missing values, duplicates, outliers, impossible values
for col, frac in [("age", .08), ("annual_income", .10), ("city", .04), ("spending_score", .05)]:
    df.loc[rng.choice(n, int(n * frac), replace=False), col] = np.nan
df.loc[rng.choice(n, 6, replace=False), "annual_income"] = rng.choice([450000, 900000, 1_200_000], 6)
df.loc[rng.choice(n, 4, replace=False), "age"] = [-5, 150, 210, 0]
df = pd.concat([df, df.sample(15, random_state=1)], ignore_index=True)
df.to_csv("raw_data.csv", index=False)
record("Load", f"Raw data: {df.shape[0]} rows x {df.shape[1]} columns")

# ---------------------------------------------------------------- 2. Inspect
missing_before = df.isna().sum()
record("Inspect", "Missing values per column: " + json.dumps(missing_before[missing_before > 0].astype(int).to_dict()))
record("Inspect", f"Duplicate rows: {int(df.duplicated().sum())}")

# ---------------------------------------------------------------- 3. Duplicates
before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
record("Remove duplicates", f"Dropped {before - len(df)} duplicate rows -> {len(df)} rows")

# ---------------------------------------------------------------- 4. Fix text inconsistencies
df["gender"] = df["gender"].str.strip().str.lower().map(
    {"male": "Male", "m": "Male", "female": "Female", "f": "Female"})
df["city"] = df["city"].str.strip().str.title()
record("Standardise text", f"gender -> {sorted(df['gender'].unique())}; city -> {sorted(df['city'].dropna().unique())}")

# ---------------------------------------------------------------- 5. Data types
df["signup_date"] = pd.to_datetime(df["signup_date"])
record("Fix dtypes", "signup_date converted to datetime64; membership to category")
df["membership"] = df["membership"].astype("category")

# ---------------------------------------------------------------- 6. Invalid values
invalid = (df["age"] < 18) | (df["age"] > 100)
record("Invalid values", f"{int(invalid.sum())} ages outside 18-100 set to NaN")
df.loc[invalid, "age"] = np.nan

# ---------------------------------------------------------------- 7. Outliers (IQR, capping)
q1, q3 = df["annual_income"].quantile([.25, .75])
iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
n_out = int(((df["annual_income"] < lo) | (df["annual_income"] > hi)).sum())
fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
ax[0].boxplot(df["annual_income"].dropna(), vert=False); ax[0].set_title("Income before capping")
df["annual_income"] = df["annual_income"].clip(lo, hi)
ax[1].boxplot(df["annual_income"].dropna(), vert=False); ax[1].set_title("Income after capping")
plt.tight_layout(); plt.savefig("outliers.png", dpi=150); plt.close()
record("Outliers", f"IQR rule bounds [{lo:.0f}, {hi:.0f}]; {n_out} income values capped")

# ---------------------------------------------------------------- 8. Missing values
df["age"] = df["age"].fillna(df["age"].median())
df["annual_income"] = df["annual_income"].fillna(df["annual_income"].median())
df["spending_score"] = df["spending_score"].fillna(df["spending_score"].mean().round())
df["city"] = df["city"].fillna(df["city"].mode()[0])
record("Missing values", "age/income -> median, spending_score -> mean, city -> mode. Remaining NaNs: "
       f"{int(df.isna().sum().sum())}")

# ---------------------------------------------------------------- 9. Feature engineering
df["tenure_days"] = (pd.Timestamp("2026-01-01") - df["signup_date"]).dt.days
df["income_per_age"] = (df["annual_income"] / df["age"]).round(2)
record("Feature engineering", "Added tenure_days and income_per_age")

# ---------------------------------------------------------------- 10. Encoding
df["gender_enc"] = df["gender"].map({"Female": 0, "Male": 1})
df["membership_enc"] = df["membership"].map({"Basic": 0, "Silver": 1, "Gold": 2, "Platinum": 3}).astype(int)
df = pd.get_dummies(df, columns=["city"], prefix="city", dtype=int)
record("Encoding", "gender -> binary, membership -> ordinal 0-3, city -> one-hot")

# ---------------------------------------------------------------- 11. Scaling
num = ["age", "annual_income", "spending_score", "tenure_days", "income_per_age"]
stats = {}
for c in num:
    mu, sd, mn, mx = df[c].mean(), df[c].std(), df[c].min(), df[c].max()
    df[f"{c}_std"] = ((df[c] - mu) / sd).round(4)          # standardisation (z-score)
    df[f"{c}_mm"] = ((df[c] - mn) / (mx - mn)).round(4)    # min-max normalisation
    stats[c] = {"mean": round(mu, 2), "std": round(sd, 2)}
record("Scaling", "Z-score (_std) and min-max (_mm) versions created for " + ", ".join(num))

# ---------------------------------------------------------------- 12. EDA
fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
df["age"].hist(ax=ax[0], bins=20); ax[0].set_title("Age")
df["annual_income"].hist(ax=ax[1], bins=20); ax[1].set_title("Annual income")
df.groupby("membership", observed=True)["spending_score"].mean().plot.bar(ax=ax[2], title="Avg spending by tier")
plt.tight_layout(); plt.savefig("eda.png", dpi=150); plt.close()
corr = df[num].corr().round(2)
corr.to_csv("correlation.csv")
record("EDA", "Saved histograms/bar chart (eda.png) and correlation matrix")

df.to_csv("cleaned_data.csv", index=False)
record("Save", f"Final data: {df.shape[0]} rows x {df.shape[1]} columns -> cleaned_data.csv")

with open("preprocessing_log.json", "w") as f:
    json.dump({"log": log, "describe": df[num].describe().round(2).to_dict(),
               "missing_before": missing_before.astype(int).to_dict(),
               "corr": corr.to_dict()}, f, indent=2)
