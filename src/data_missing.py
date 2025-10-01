# Purpose: Introduce missing values into the synthetic water dataset
import pandas as pd
import numpy as np
import os

# Load the synthetic dataset
df = pd.read_csv("data/processed/X_synthetic.csv")

# Set the random seed for reproducibility
np.random.seed(42)

# Define missing rate (10% of the data)
missing_rate = 0.1

# Introduce missing values randomly
df_missing = df.copy()
for col in df_missing.columns:
    df_missing.loc[df_missing.sample(frac=missing_rate).index, col] = np.nan

# Create processed folder if it doesn't exist
os.makedirs("data/processed", exist_ok=True)

# Save the dataset with missing values
df_missing.to_csv("data/processed/water_synthetic_missing.csv", index=False)

print(f"Dataset with missing values saved: {df_missing.shape[0]} rows, {df_missing.shape[1]} columns")
