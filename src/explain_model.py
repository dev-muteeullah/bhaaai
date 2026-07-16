import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("outputs/final_dataset.csv")

X = df.drop(columns=["target"])

# Load trained model
model = joblib.load("models/xgboost_model.pkl")

# Create SHAP Explainer
explainer = shap.TreeExplainer(model)

print("Calculating SHAP values...")

# Use first 1000 samples for faster visualization
sample = X.sample(1000, random_state=42)

shap_values = explainer.shap_values(sample)

print("Done!")

# Summary Plot
shap.summary_plot(
    shap_values,
    sample,
    show=False
)

plt.tight_layout()

plt.savefig("outputs/shap_summary.png", dpi=300)

plt.show()

print("SHAP Summary Saved!")