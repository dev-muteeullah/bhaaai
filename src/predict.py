import joblib
import pandas as pd

# ==========================================
# Load Model & Encoders
# ==========================================

model = joblib.load("models/xgboost_model.pkl")
encoders = joblib.load("models/label_encoders.pkl")

print("=" * 60)
print("         BHAAAI Student Risk Prediction")
print("=" * 60)

# ==========================================
# Helper Function
# ==========================================

def get_encoded_input(column_name, prompt):
    encoder = encoders[column_name]

    print(f"\nAvailable {column_name}:")
    print(", ".join(encoder.classes_))

    while True:
        value = input(f"{prompt}: ").strip()

        if value in encoder.classes_:
            return encoder.transform([value])[0]

        print("\n❌ Invalid Input!")
        print("Please choose one of the above options.\n")


# ==========================================
# Categorical Inputs
# ==========================================

code_module = get_encoded_input(
    "code_module",
    "Code Module"
)

code_presentation = get_encoded_input(
    "code_presentation",
    "Code Presentation"
)

gender = get_encoded_input(
    "gender",
    "Gender"
)

region = get_encoded_input(
    "region",
    "Region"
)

highest_education = get_encoded_input(
    "highest_education",
    "Highest Education"
)

age_band = get_encoded_input(
    "age_band",
    "Age Band"
)

disability = get_encoded_input(
    "disability",
    "Disability"
)

# ==========================================
# Numerical Inputs
# ==========================================

print("\nEnter Numerical Information\n")

num_of_prev_attempts = int(input("Previous Attempts: "))
studied_credits = int(input("Studied Credits: "))

average_score = float(input("Average Score: "))
max_score = float(input("Maximum Score: "))
min_score = float(input("Minimum Score: "))
total_assessments = float(input("Total Assessments: "))

total_clicks = float(input("Total LMS Clicks: "))
average_clicks = float(input("Average Clicks: "))
max_clicks = float(input("Maximum Clicks: "))
total_activities = float(input("Total Activities: "))

date_registration = float(input("Registration Date: "))

# ==========================================
# Feature Engineering
# ==========================================

score_range = max_score - min_score

clicks_per_assessment = total_clicks / (total_assessments + 1)

clicks_per_credit = total_clicks / studied_credits

# ==========================================
# Create DataFrame
# ==========================================

student = pd.DataFrame([{
    "code_module": code_module,
    "code_presentation": code_presentation,
    "gender": gender,
    "region": region,
    "highest_education": highest_education,
    "age_band": age_band,
    "num_of_prev_attempts": num_of_prev_attempts,
    "studied_credits": studied_credits,
    "disability": disability,
    "average_score": average_score,
    "max_score": max_score,
    "min_score": min_score,
    "total_assessments": total_assessments,
    "total_clicks": total_clicks,
    "average_clicks": average_clicks,
    "max_clicks": max_clicks,
    "total_activities": total_activities,
    "date_registration": date_registration,
    "score_range": score_range,
    "clicks_per_assessment": clicks_per_assessment,
    "clicks_per_credit": clicks_per_credit
}])

# ==========================================
# Prediction
# ==========================================

prediction = model.predict(student)[0]
probability = model.predict_proba(student)[0]

print("\n" + "=" * 60)

if prediction == 0:
    print("Prediction : SAFE Student ✅")
else:
    print("Prediction : AT RISK Student ⚠️")

print(f"\nProbability (Safe)    : {probability[0]*100:.2f}%")
print(f"Probability (At Risk) : {probability[1]*100:.2f}%")

print("=" * 60)