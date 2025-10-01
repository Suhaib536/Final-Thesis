# src/plot_metrics.py
# Purpose: Compare baseline model metrics visually

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os

# -----------------------------
# Read all metrics CSVs
# -----------------------------
metrics_files = glob.glob("results/*_metrics.csv")
metrics_list = []

for file in metrics_files:
    df = pd.read_csv(file)
    # Take only the 'accuracy' row for simplicity
    if 'accuracy' in df['Unnamed: 0'].values:
        acc_row = df[df['Unnamed: 0'] == 'accuracy']
        metrics_list.append({
            'model': acc_row['model'].values[0],
            'accuracy': acc_row['precision'].values[0],
            'precision': acc_row['precision'].values[0],
            'recall': acc_row['recall'].values[0],
            'f1-score': acc_row['f1-score'].values[0]
        })

metrics_df = pd.DataFrame(metrics_list)

# -----------------------------
# Plot comparison
# -----------------------------
metrics_df_melt = metrics_df.melt(id_vars='model', var_name='metric', value_name='score')

plt.figure(figsize=(8,5))
sns.barplot(data=metrics_df_melt, x='metric', y='score', hue='model')
plt.ylim(0,1)
plt.title("Baseline Model Comparison - Water Potability")
plt.ylabel("Score")
plt.xlabel("Metric")
plt.legend(title='Model')
plt.tight_layout()

# Save figure
os.makedirs("results/figures", exist_ok=True)
plt.savefig("results/figures/baseline_comparison.png", dpi=300)
plt.show()
