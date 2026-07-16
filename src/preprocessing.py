import pandas as pd

# Load datasets
student_info = pd.read_csv("data/studentInfo.csv")
student_assessment = pd.read_csv("data/studentAssessment.csv")
student_vle = pd.read_csv("data/studentVle.csv")
student_registration = pd.read_csv("data/studentRegistration.csv")

print("Datasets Loaded Successfully!")

#Assessment Features
assessment_features = (
    student_assessment
    .groupby("id_student")
    .agg(
        average_score=("score", "mean"),
        max_score=("score", "max"),
        min_score=("score", "min"),
        total_assessments=("score", "count")
    )
    .reset_index()
)

print(assessment_features.head())

#Aggregate LMS (VLE) Activity
vle_features = (
    student_vle
    .groupby("id_student")
    .agg(
        total_clicks=("sum_click", "sum"),
        average_clicks=("sum_click", "mean"),
        max_clicks=("sum_click", "max"),
        total_activities=("id_site", "count")
    )
    .reset_index()
)

print(vle_features.head())

#Merge Assessment Features
merged_df = student_info.merge(
    assessment_features,
    on="id_student",
    how="left"
)

print(merged_df.shape)
print(merged_df.head())

#Merge VLE Features
merged_df = merged_df.merge(
    vle_features,
    on="id_student",
    how="left"
)

print(merged_df.shape)
print(merged_df.head())

#Merge Registration
merged_df = merged_df.merge(
    student_registration,
    on=["id_student", "code_module", "code_presentation"],
    how="left"
)

print(merged_df.shape)
print(merged_df.head())

#check missing values
print("\nMissing Values")
print(merged_df.isnull().sum())

#Duplicate Check
print("\nDuplicate Rows:", merged_df.duplicated().sum())

#Data Types
print("\nData Types")
print(merged_df.dtypes)

#Save Master Dataset (Backup)
import os

os.makedirs("outputs", exist_ok=True)

merged_df.to_csv("outputs/master_dataset.csv", index=False)

print("Master Dataset Saved!")