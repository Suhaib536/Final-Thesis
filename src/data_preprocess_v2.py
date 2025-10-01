# Purpose: Preprocess synthetic water dataset for ML (impute, scale, split)
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import os

# Load dataset
df = pd.read_csv("data/processed/X_missing.csv")

# Separate features and target
X = df.drop("Potability", axis=1)
y = df["Potability"]

# Impute missing values with mean
imputer = SimpleImputer(strategy="mean")
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# Scale features
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X_imputed), columns=X.columns)

# Train-test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Create processed folder if it doesn't exist
os.makedirs("data/processed", exist_ok=True)

# Save processed datasets
X_train.to_csv("data/processed/X_train.csv", index=False)
X_test.to_csv("data/processed/X_test.csv", index=False)
y_train.to_csv("data/processed/y_train.csv", index=False)
y_test.to_csv("data/processed/y_test.csv", index=False)

print("✅ Preprocessed datasets saved in data/processed/")
