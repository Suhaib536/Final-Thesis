# src/train_central.py
# Purpose: Train baseline models (RF, XGBoost, NN) on water dataset and save evaluation metrics

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from xgboost import XGBClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

# -----------------------------
# Load train/test data
# -----------------------------
X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv")

# -----------------------------
# Helper to save metrics
# -----------------------------
def save_metrics(model_name, y_true, y_pred):
    report = classification_report(y_true, y_pred, output_dict=True)
    df = pd.DataFrame(report).transpose()
    df['model'] = model_name
    df.to_csv(f"results/{model_name}_metrics.csv", index=True)
    print(f"✅ Metrics saved for {model_name}")

# -----------------------------
# Model 1: Random Forest
# -----------------------------
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train.values.ravel())
y_pred_rf = rf.predict(X_test)
save_metrics("RandomForest", y_test, y_pred_rf)

# -----------------------------
# Model 2: XGBoost
# -----------------------------
xgb = XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric="logloss", random_state=42)
xgb.fit(X_train, y_train.values.ravel())
y_pred_xgb = xgb.predict(X_test)
save_metrics("XGBoost", y_test, y_pred_xgb)

# -----------------------------
# Model 3: Simple Neural Network
# -----------------------------
input_dim = X_train.shape[1]
nn = Sequential([
    Dense(32, input_dim=input_dim, activation='relu'),
    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid')  # binary classification
])
nn.compile(optimizer=Adam(0.001), loss='binary_crossentropy', metrics=['accuracy'])
nn.fit(X_train, y_train, epochs=20, batch_size=32, verbose=1)
y_pred_nn = (nn.predict(X_test) > 0.5).astype(int)
save_metrics("NeuralNetwork", y_test, y_pred_nn)
