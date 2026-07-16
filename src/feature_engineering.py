import os
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

# =====================================================
# Load Cleaned Dataset
# =====================================================

df = pd.read_csv("outputs/cleaned_dataset.csv")

print("Dataset Loaded Successfully")
print(df.shape)

#Remove final_result (target)
df.drop(columns=["final_result"], inplace=True)

#Encode Categorical Columns
categorical_cols = [
    "code_module",
    "code_presentation",
    "gender",
    "region",
    "highest_education",
    "age_band",
    "disability"
]
label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

    label_encoders[col] = le

print("Categorical Features Encoded Successfully!")

#Create New Features
df["score_range"] = df["max_score"] - df["min_score"]

#Engagement Ratio
df["clicks_per_assessment"] = (
    df["total_clicks"] /
    (df["total_assessments"] + 1)
)

#Credits Efficiency
df["clicks_per_credit"] = (
    df["total_clicks"] /
    df["studied_credits"]
)

#Final Check
print(df.info())
print(df.head())

# =====================================================
# Save Final Dataset
# =====================================================

os.makedirs("outputs", exist_ok=True)
df.to_csv("outputs/final_dataset.csv", index=False)

print("Final Dataset Saved Successfully!")

# =====================================================
# Save Label Encoders
# =====================================================

os.makedirs("models", exist_ok=True)

joblib.dump(label_encoders, "models/label_encoders.pkl")

print("Label Encoders Saved Successfully!")