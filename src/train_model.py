import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# =====================================================
# Load Final Dataset
# =====================================================

df = pd.read_csv("outputs/final_dataset.csv")

print("Final Dataset Loaded Successfully!")
print(df.shape)

# =====================================================
# Features & Target
# =====================================================

X = df.drop(columns=["target"])
y = df["target"]

print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)

# =====================================================
# Train-Test Split
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# =====================================================
# XGBoost Model
# =====================================================

model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=6,
    random_state=42,
    eval_metric="logloss"
)

print("\nTraining XGBoost...")

model.fit(X_train, y_train)

print("Training Complete!")

# =====================================================
# Save Model
# =====================================================

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/xgboost_model.pkl")

print("\nModel Saved Successfully!")