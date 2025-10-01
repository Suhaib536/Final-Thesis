# Purpose: Generate synthetic water quality samples and simulate missing data

import pandas as pd
import numpy as np
import os

# ---------- 1. Load Original Processed Data ----------
def load_processed_data(path="data/processed/X_train.csv"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run data_preprocess.py first.")
    df = pd.read_csv(path)
    print(f"Processed data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

# ---------- 2. Generate Synthetic Samples ----------
def generate_synthetic(df, n_samples=10000, random_seed=42):
    """Create synthetic data using Gaussian noise around original features"""
    np.random.seed(random_seed)
    synthetic_data = {}
    for col in df.columns:
        col_mean = df[col].mean()
        col_std = df[col].std()
        synthetic_data[col] = np.random.normal(loc=col_mean, scale=col_std, size=n_samples)
    synthetic_df = pd.DataFrame(synthetic_data)
    print(f"Synthetic data generated: {n_samples} samples")
    return synthetic_df


# ---------- 3. Simulate Missing Data ----------
def introduce_missing_data(df, missing_rate=0.1, random_seed=42):
    """Randomly set a fraction of entries to NaN"""
    np.random.seed(random_seed)
    df_missing = df.copy()
    total_values = df_missing.size
    n_missing = int(total_values * missing_rate)
    missing_indices = (
        np.random.randint(0, df_missing.shape[0], n_missing),
        np.random.randint(0, df_missing.shape[1], n_missing)
    )
    df_missing.values[missing_indices] = np.nan
    print(f"Introduced missing data at {missing_rate*100}% of entries")
    return df_missing

# ---------- 4. Save Synthetic & Missing Data ----------
def save_synthetic_data(df_synth, df_missing):
    os.makedirs("data/processed", exist_ok=True)
    df_synth.to_csv("data/processed/X_synthetic.csv", index=False)
    df_missing.to_csv("data/processed/X_missing.csv", index=False)
    print("Synthetic and missing-data files saved in data/processed/ folder")

# ---------- Main ----------
def main():
    df = load_processed_data()
    df_synth = generate_synthetic(df, n_samples=10000)
    df_missing = introduce_missing_data(df_synth, missing_rate=0.1)
    save_synthetic_data(df_synth, df_missing)
    print("✅ Synthetic data generation and missing data simulation complete!")

if __name__ == "__main__":
    main()
