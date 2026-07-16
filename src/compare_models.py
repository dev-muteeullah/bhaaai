import os
import warnings
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

warnings.filterwarnings("ignore")

# =====================================================
# Load Dataset
# =====================================================

df = pd.read_csv("outputs/final_dataset.csv")

print("=" * 70)
print("        BHAAAI MODEL COMPARISON")
print("=" * 70)

X = df.drop(columns=["target"])
y = df["target"]

# =====================================================
# Train Test Split
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# =====================================================
# Scale ONLY for Logistic Regression
# =====================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================================================
# Models
# =====================================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=5000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        criterion="gini",
        max_depth=6,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        learning_rate=0.1,
        max_depth=6,
        n_estimators=200,
        random_state=42
    )
}

# =====================================================
# Train & Evaluate
# =====================================================

results = []

for name, model in models.items():

    print(f"\nTraining {name}...")

    # Logistic Regression uses scaled data
    if name == "Logistic Regression":

        model.fit(X_train_scaled, y_train)

        y_pred = model.predict(X_test_scaled)

        y_prob = model.predict_proba(X_test_scaled)[:, 1]

    else:

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(y_test, y_pred)

    recall = recall_score(y_test, y_pred)

    f1 = f1_score(y_test, y_pred)

    roc = roc_auc_score(y_test, y_prob)

    results.append({

        "Model": name,

        "Accuracy": round(accuracy, 4),

        "Precision": round(precision, 4),

        "Recall": round(recall, 4),

        "F1 Score": round(f1, 4),

        "ROC-AUC": round(roc, 4)

    })

# =====================================================
# Results
# =====================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n")
print("=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

print(results_df)

# =====================================================
# Save Results
# =====================================================

os.makedirs("outputs", exist_ok=True)

results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

# =====================================================
# Best Model
# =====================================================

best = results_df.iloc[0]

print("\n")
print("=" * 70)

print("🏆 BEST MODEL")

print("=" * 70)

print(f"Model      : {best['Model']}")
print(f"Accuracy   : {best['Accuracy']}")
print(f"Precision  : {best['Precision']}")
print(f"Recall     : {best['Recall']}")
print(f"F1 Score   : {best['F1 Score']}")
print(f"ROC-AUC    : {best['ROC-AUC']}")

print("=" * 70)

print("\nComparison table saved successfully.")

print("Location : outputs/model_comparison.csv")