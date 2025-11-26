
# deployment/model_api.py

import sys
import os
from flask import Flask, request, jsonify
import joblib
import pandas as pd

# -------------------------------
# Ensure 'src' is importable
# -------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.preprocess import preprocess  # now it will work

# -------------------------------
# Flask app
# -------------------------------
app = Flask(__name__)

# -------------------------------
# Paths for model and optional scaler
# -------------------------------
MODEL_PATH = os.path.join(PROJECT_ROOT, "readmission_model.pkl")
SCALER_PATH = os.path.join(PROJECT_ROOT, "scaler.pkl")  # if you saved a scaler

# Load trained model
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
model = joblib.load(MODEL_PATH)

# Load scaler if available
scaler = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None

# -------------------------------
# Routes
# -------------------------------
@app.route("/", methods=["GET"])
def home():
    return "Hospital Readmission Prediction API is running!"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    
    # Convert input JSON to DataFrame
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    elif isinstance(data, list):
        df = pd.DataFrame(data)
    else:
        return jsonify({"error": "Invalid input format. Send a JSON dict or list of dicts."}), 400
    
    try:
        # Preprocess input using the same steps as training
        X, _ = preprocess(df, fit_scaler=False, scaler=scaler)
        
        # Make predictions
        pred = model.predict(X)
        prob = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None
        
        # Return results
        results = []
        for i in range(len(pred)):
            results.append({
                "readmission_risk": int(pred[i]),
                "probability": float(prob[i]) if prob is not None else None
            })
        
        return jsonify(results if len(results) > 1 else results[0])
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# -------------------------------
# Run the app
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
