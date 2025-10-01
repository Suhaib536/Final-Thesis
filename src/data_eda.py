# Purpose: Perform exploratory data analysis on water quality dataset

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load processed/synthetic dataset
df = pd.read_csv("data/raw/water_potability.csv")
  # replace with your path

# Quick overview
print("Dataset shape:", df.shape)
print(df.head())
print(df.info())
print(df.describe())

# Check missing values
print("\nMissing values:\n", df.isnull().sum())

# Correlation heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation")
plt.show()

# Target distribution (Potable vs Not Potable)
plt.figure(figsize=(6,4))
sns.countplot(x="Potability", data=df)
plt.title("Target Distribution")
plt.show()
