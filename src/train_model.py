
# train_model.py
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from src.preprocess import load_data, preprocess

# Get project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Build dataset path
DATA_PATH = os.path.join(BASE_DIR, "data", "sample_patient_data.csv")

# Path to save model
MODEL_PATH = os.path.join(BASE_DIR, "readmission_model.pkl")

if __name__ == "__main__":

    print("Loading data from:", DATA_PATH)
    df = load_data(DATA_PATH)

    X, y = preprocess(df, fit_scaler=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    # Save model
    joblib.dump(model, MODEL_PATH)

    print("Model saved to:", MODEL_PATH)
    print("Training complete.")
