
import os
import logging
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("fastapi_service")

app = FastAPI(title="Breast Cancer Prediction API")

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.joblib")
DECISION_THRESHOLD = float(os.getenv("DECISION_THRESHOLD", "0.5"))

model = None
prediction_count = 0


@app.on_event("startup")
def load_model():
    global model

    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        logger.info(f"Model successfully loaded from {MODEL_PATH}")
    else:
        logger.error(f"Model file not found at {MODEL_PATH}")


class PatientData(BaseModel):
    features: list[float]


@app.get("/health")
def health_check():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return {
        "status": "healthy",
        "threshold": DECISION_THRESHOLD
    }


@app.get("/stats")
def get_stats():
    return {
        "prediction_count": prediction_count
    }


@app.post("/predict")
def predict(data: PatientData):
    global prediction_count

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    if len(data.features) != 30:
        raise HTTPException(
            status_code=400,
            detail=f"Expected 30 features, got {len(data.features)}"
        )

    try:
        df = pd.DataFrame([data.features])
        probs = model.predict_proba(df)[0]

        malignant_prob = float(probs[0])
        is_malignant = malignant_prob >= DECISION_THRESHOLD

        prediction_count += 1

        return {
            "malignant_probability": malignant_prob,
            "decision_threshold": DECISION_THRESHOLD,
            "is_malignant": is_malignant,
            "prediction": "Malignant" if is_malignant else "Benign"
        }

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
