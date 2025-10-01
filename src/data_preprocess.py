# Purpose: Full preprocessing for water-potability dataset: missing values, normalization, train/test split

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------- 1. Load Dataset ----------
def load_data(path="data/raw/water_potability.csv"):
    """Load dataset as pandas DataFrame"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found.")
    df = pd.read_csv(path)
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

# ---------- 2. Handle Missing Values ----------
def handle_missing(df):
    """Impute missing numeric values with median"""
    df_imputed = df.copy()
    numeric_cols = df_imputed.select_dtypes(include=np.number).columns
    for col in numeric_cols:
        median_val = df_imputed[col].median()
        df_imputed[col].fillna(median_val, inplace=True)
    print("Missing values handled using median imputation")
    return df_imputed

# ---------- 3. Feature Scaling ----------
def normalize_features(df, target_col="Potability"):
    """Standardize numeric features, keep target untouched"""
    df_scaled = df.copy()
    features = df_scaled.drop(columns=[target_col])
    scaler = StandardScaler()
    df_scaled[features.columns] = scaler.fit_transform(features)
    print("Features normalized (zero mean, unit variance)")
    return df_scaled

# ---------- 4. Train/Test Split ----------
def split_data(df, target_col="Potability", test_size=0.2, random_seed=42):
    """Split dataset into train and test sets"""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_seed, stratify=y
    )
    print(f"Train/Test split: {X_train.shape[0]}/{X_test.shape[0]} samples")
    return X_train, X_test, y_train, y_test

# ---------- 5. Save Processed Data ----------
def save_processed_data(X_train, X_test, y_train, y_test):
    os.makedirs("data/processed", exist_ok=True)
    X_train.to_csv("data/processed/X_train.csv", index=False)
    X_test.to_csv("data/processed/X_test.csv", index=False)
    y_train.to_csv("data/processed/y_train.csv", index=False)
    y_test.to_csv("data/processed/y_test.csv", index=False)
    print("Processed data saved in data/processed/ folder")

# ---------- Main ----------
def main():
    df = load_data()
    df = handle_missing(df)
    df = normalize_features(df)
    X_train, X_test, y_train, y_test = split_data(df)
    save_processed_data(X_train, X_test, y_train, y_test)
    print("✅ Data preprocessing complete!")

if __name__ == "__main__":
    main()
