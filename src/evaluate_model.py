
import os
import sys
import joblib
from sklearn.metrics import confusion_matrix, classification_report
from src.preprocess import load_data, preprocess

# Add project root to sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

# Paths
MODEL_PATH = os.path.join(BASE_DIR, "readmission_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "sample_patient_data.csv")

if __name__ == "__main__":
    # Load model
    model = joblib.load(MODEL_PATH)
    print("Loaded model from:", MODEL_PATH)

    # Load and preprocess data
    df = load_data(DATA_PATH)
    X, y = preprocess(df, fit_scaler=False)

    # Evaluate model
    y_pred = model.predict(X)
    print("Confusion Matrix:\n", confusion_matrix(y, y_pred))
    print("\nClassification Report:\n", classification_report(y, y_pred))
