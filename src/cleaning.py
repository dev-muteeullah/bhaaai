import os
import pandas as pd

# ==========================================================
# BHAAAI - Data Cleaning
# ==========================================================

# Load Master Dataset
df = pd.read_csv("outputs/master_dataset.csv")

print("=" * 60)
print("Master Dataset Loaded Successfully")
print("=" * 60)

print(f"\nDataset Shape: {df.shape}")

# ==========================================================
# Missing Values
# ==========================================================

print("\n" + "=" * 60)
print("Missing Values")
print("=" * 60)

print(df.isnull().sum())

# ==========================================================
# Duplicate Rows
# ==========================================================

print("\n" + "=" * 60)
print("Duplicate Rows")
print("=" * 60)

print(df.duplicated().sum())

# ==========================================================
# Create Binary Target
# 0 = Safe
# 1 = At Risk
# ==========================================================

df["target"] = df["final_result"].map({
    "Pass": 0,
    "Distinction": 0,
    "Fail": 1,
    "Withdrawn": 1
})

print("\nTarget Distribution")
print(df["target"].value_counts())

# ==========================================================
# Analyze Missing Values
# ==========================================================

print("\n" + "=" * 60)
print("Missing Assessment Scores by Final Result")
print("=" * 60)

print(
    df[df["average_score"].isna()]["final_result"].value_counts()
)

print("\n" + "=" * 60)
print("Missing LMS Clicks by Final Result")
print("=" * 60)

print(
    df[df["total_clicks"].isna()]["final_result"].value_counts()
)

# ==========================================================
# Drop Unnecessary Columns
# ==========================================================

columns_to_drop = [
    "id_student",
    "imd_band",
    "date_unregistration"
]

df.drop(columns=columns_to_drop, inplace=True)

# ==========================================================
# Fill Missing Assessment Features
# ==========================================================

assessment_cols = [
    "average_score",
    "max_score",
    "min_score",
    "total_assessments"
]

df[assessment_cols] = df[assessment_cols].fillna(0)

# ==========================================================
# Fill Missing LMS Features
# ==========================================================

vle_cols = [
    "total_clicks",
    "average_clicks",
    "max_clicks",
    "total_activities"
]

df[vle_cols] = df[vle_cols].fillna(0)

# ==========================================================
# Fill Registration Date
# ==========================================================

df["date_registration"] = df["date_registration"].fillna(
    df["date_registration"].median()
)

# ==========================================================
# Verify Missing Values After Cleaning
# ==========================================================

print("\n" + "=" * 60)
print("Missing Values After Cleaning")
print("=" * 60)

print(df.isnull().sum())

# ==========================================================
# Final Dataset Information
# ==========================================================

print("\n" + "=" * 60)
print("Final Dataset Information")
print("=" * 60)

print(f"Dataset Shape: {df.shape}")

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

# ==========================================================
# Save Cleaned Dataset
# ==========================================================

os.makedirs("outputs", exist_ok=True)

df.to_csv("outputs/cleaned_dataset.csv", index=False)

print("\n" + "=" * 60)
print("Cleaned Dataset Saved Successfully!")
print("Location: outputs/cleaned_dataset.csv")
print("=" * 60)