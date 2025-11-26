
import os
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def load_data(filepath):
    return pd.read_csv(filepath)

def preprocess(df, fit_scaler=False):

    # 1. Separate target column if present
    target = None
    if "readmitted" in df.columns:
        target = df["readmitted"]
        df = df.drop("readmitted", axis=1)

    # 2. Identify numeric & categorical columns
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
    categorical_cols = df.select_dtypes(include=["object"]).columns

    # 3. Build preprocessing pipeline
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols)
        ]
    )

    if fit_scaler:
        X = preprocessor.fit_transform(df)

        # Save scaler pipeline
        BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        DEPLOY_DIR = os.path.join(BASE_DIR, "deployment")
        os.makedirs(DEPLOY_DIR, exist_ok=True)

        scaler_path = os.path.join(DEPLOY_DIR, "preprocessor.joblib")
        joblib.dump(preprocessor, scaler_path)

    else:
        BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        scaler_path = os.path.join(BASE_DIR, "deployment", "preprocessor.joblib")
        preprocessor = joblib.load(scaler_path)
        X = preprocessor.transform(df)

    return X, target
