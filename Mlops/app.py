from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import numpy as np
import pandas as pd
import joblib
import os

# =========================
# Paths
# =========================
ARTIFACT_DIR = "artifacts"
PREPROCESSOR_PATH = os.path.join(ARTIFACT_DIR, "preprocessor.joblib")
FEATURES_PATH = os.path.join(ARTIFACT_DIR, "features.joblib")

SVM_PATH = "linear_svm.joblib"
XGB_PATH = "xgboost.joblib"

# =========================
# FastAPI app
# =========================
app = FastAPI(
    title="Breast Cancer Prediction API",
    description="Primary XGBoost with Linear SVM fallback",
    version="1.0",
)

# =========================
# Global holders
# =========================
preprocessor = None
svm_model = None
xgb_model = None
feature_names = None


# =========================
# Startup: load artifacts
# =========================
@app.on_event("startup")
def load_artifacts():
    global preprocessor, svm_model, xgb_model, feature_names

    try:
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        svm_model = joblib.load(SVM_PATH)
        xgb_model = joblib.load(XGB_PATH)
        feature_names = joblib.load(FEATURES_PATH)
    except Exception as e:
        raise RuntimeError(f"Failed to load artifacts: {e}")


# =========================
# Input schema
# =========================
class BreastCancerInput(BaseModel):
    features: list[float] = Field(
        ...,
        example=[0.0] * 23,
        description="List of 23 numeric WDBC features after feature selection",
    )


# =========================
# Prediction endpoint
# =========================
@app.post("/predict")
def predict(input_data: BreastCancerInput):
    if len(input_data.features) != len(feature_names):
        raise HTTPException(
            status_code=400,
            detail=f"Expected exactly {len(feature_names)} features",
        )

    # Convert to DataFrame with correct column names
    X = np.array(input_data.features).reshape(1, -1)
    X_df = pd.DataFrame(X, columns=feature_names)

    # Preprocess
    X_prepared = preprocessor.transform(X_df)

    # -------------------------
    # Primary model: XGBoost
    # -------------------------
    xgb_proba = xgb_model.predict_proba(X_prepared)[:, 1][0]

    if xgb_proba >= 0.05:
        return {
            "prediction": "Malignant",
            "confidence": round(float(xgb_proba), 4),
            "model_used": "XGBoost",
        }

    # -------------------------
    # Fallback model: Linear SVM
    # -------------------------
    svm_score = svm_model.decision_function(X_prepared)[0]
    prediction = int(svm_score >= -0.03999239858199275)

    return {
        "prediction": "Malignant" if prediction else "Benign",
        "confidence": round(float(svm_score), 4),
        "model_used": "Linear SVM (fallback)",
    }


# =========================
# Health check
# =========================
@app.get("/health")
def health():
    return {"status": "ok"}
