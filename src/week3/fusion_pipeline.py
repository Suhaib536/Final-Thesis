# Purpose: Fuse water & synthetic datasets, perform basic EDA, and save train/test splits

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os

# 1️⃣ Load datasets
water_path = "data/processed/water_potability.csv"
synthetic_path = "data/processed/X_synthetic.csv"

df_water = pd.read_csv(water_path)
df_synth = pd.read_csv(synthetic_path)

print(f"Water dataset: {df_water.shape}")
print(f"Synthetic dataset: {df_synth.shape}")

# 2️⃣ Basic sanity check: same number of rows?
if len(df_water) != len(df_synth):
    print("⚠️ Warning: Row count mismatch! Using min rows")
    min_rows = min(len(df_water), len(df_synth))
    df_water = df_water.iloc[:min_rows]
    df_synth = df_synth.iloc[:min_rows]

# 3️⃣ Fuse datasets
df_fused = pd.concat([df_water.reset_index(drop=True),
                      df_synth.reset_index(drop=True)], axis=1)

# 4️⃣ Check for missing values
missing_summary = df_fused.isnull().sum()
print("Missing values per column:")
print(missing_summary)

# 5️⃣ Quick EDA: histograms & correlation heatmap
plt.figure(figsize=(12,8))
df_fused.hist(bins=20)
plt.tight_layout()
plt.savefig("results/fused_histograms.png")
plt.close()

plt.figure(figsize=(10,8))
import seaborn as sns
sns.heatmap(df_fused.corr(), annot=True, fmt=".2f")
plt.tight_layout()
plt.savefig("results/fused_correlation.png")
plt.close()

# 6️⃣ Train/test split
X = df_fused.drop("Potability", axis=1, errors='ignore')  # target column may vary
y = df_fused["Potability"] if "Potability" in df_fused else None

if y is not None:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train.to_csv("data/processed/X_train.csv", index=False)
    X_test.to_csv("data/processed/X_test.csv", index=False)
    y_train.to_csv("data/processed/y_train.csv", index=False)
    y_test.to_csv("data/processed/y_test.csv", index=False)
else:
    df_fused.to_csv("data/processed/fused_dataset.csv", index=False)

# 7️⃣ Save fused dataset
df_fused.to_csv("data/processed/fused_full.csv", index=False)
print("✅ Fused dataset saved as data/processed/fused_full.csv")

# 8️⃣ Save week3_notes.md
os.makedirs("docs", exist_ok=True)
with open("docs/week3_notes.md", "w") as f:
    f.write("# Week 3 - Dataset Fusion Notes\n")
    f.write(f"Water dataset shape: {df_water.shape}\n")
    f.write(f"Synthetic dataset shape: {df_synth.shape}\n")
    f.write(f"Fused dataset shape: {df_fused.shape}\n")
    f.write("\nEDA: histograms and correlation matrix saved in results/\n")
    f.write("Train/test splits saved in data/processed/\n")
    f.write("Any warnings about row mismatch were handled.\n")
