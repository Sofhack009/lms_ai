# backend/api/routes/predictor.py

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, root_validator
from typing import List, Union
from backend.app.services.predictor import PredictorService
import os
import traceback

router = APIRouter(
    tags=["predictor"]
)

# ---------------------
# Pydantic Request Model
# ---------------------
class PredictRequest(BaseModel):
    features: Union[List[float], List[List[float]]]  # Accepts both 1D and 2D lists

    class Config:
        schema_extra = {
            "example": {
                "features": [0.2, 0.5, 0.1, 0.8, 0.3]  # or [[0.2, 0.5, ...]]
            }
        }

    @root_validator(pre=True, allow_reuse=True)  # ✅ Prevent duplicate validator errors
    def normalize_input(cls, values):
        features = values.get("features")

        # Reject None or empty
        if not features:
            raise ValueError("`features` cannot be empty")

        # 1D case
        if isinstance(features[0], (float, int)):
            values["features"] = [features]
        elif isinstance(features[0], list):
            # Ensure each sublist is valid
            for row in features:
                if not isinstance(row, list) or not all(isinstance(x, (float, int)) for x in row):
                    raise ValueError("Each item in features must be a list of floats")
        else:
            raise ValueError("`features` must be a list of floats or list of list of floats")

        return values

# ---------------------
# Pydantic Response Model
# ---------------------
class PredictionResponse(BaseModel):
    label: str
    confidence: float

# ---------------------
# Load Config Path (Safe for tests)
# ---------------------
CONFIG_PATH = os.getenv("PREDICTOR_CONFIG_PATH", "config/config.yaml")

# ---------------------
# Initialize Predictor Service
# ---------------------
try:
    predictor_service = PredictorService(config_path=CONFIG_PATH)
except FileNotFoundError as e:
    # Log the error or handle gracefully in dev/test mode
    predictor_service = None
    print(f"[WARNING] PredictorService not initialized: {e}")

# ---------------------
# Health Check Endpoint
# ---------------------
@router.get("/health")
async def health_check():
    return {"status": "ok"}

# ---------------------
# Prediction Endpoint
# ---------------------
@router.post("/", response_model=List[PredictionResponse])
async def predict(request: PredictRequest):
    if predictor_service is None:
        raise HTTPException(status_code=503, detail="Predictor not initialized")

    try:
        results = predictor_service.predict(request.features)
        return results
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
