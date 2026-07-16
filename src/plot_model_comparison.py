import pandas as pd
import matplotlib.pyplot as plt

# Load comparison results
df = pd.read_csv("outputs/model_comparison.csv")

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]

plt.figure(figsize=(10,6))

x = range(len(metrics))

for _, row in df.iterrows():
    plt.plot(
        metrics,
        [row[m] for m in metrics],
        marker="o",
        linewidth=2,
        label=row["Model"]
    )

plt.title("Model Performance Comparison", fontsize=16)
plt.xlabel("Evaluation Metrics")
plt.ylabel("Score")
plt.ylim(0.75, 1.0)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()

plt.savefig("outputs/model_comparison_graph.png", dpi=300)
plt.show()

print("Graph saved to outputs/model_comparison_graph.png")