# backend/api/routes/predictor.py

from fastapi import APIRouter, HTTPException,  Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, root_validator
from typing import List, Union
from backend.app.models.schema import StructuredInput
from backend.app.schemas import ResultResponse
from backend.app.services.predictor import PredictorService
from ss.lms.core.preprocess.preprocessor import StudentProfilePreprocessor
import os, traceback
import logging

router = APIRouter(tags=["predictor"])
logger = logging.getLogger(__name__)

# ---------------------
# Endpoint 1: Feature Vector Input
# ---------------------
class PredictRequest(BaseModel):
    features: Union[List[float], List[List[float]]]

    class Config:
        schema_extra = {
            "example": {"features": [[6, 7, 8, 5, 6]]}
        }

    @root_validator(pre=True, allow_reuse=True)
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
                if not all(isinstance(x, (float, int)) for x in row):
                    raise ValueError("Each feature must be numeric")
        else:
            raise ValueError("Invalid `features` format")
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
except Exception as e:
    predictor_service = None
    print(f"[WARNING] PredictorService not initialized: {e}")

# ---------------------
# Health Check Endpoint
# ---------------------
@router.get("/health")
async def health_check():
    return {"status": "ok"}

@router.post("/", response_model=List[PredictionResponse])
async def predict_vector(request: PredictRequest):
    if predictor_service is None:
        raise HTTPException(status_code=503, detail="Predictor not initialized")
    try:
        return predictor_service.predict(request.features)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

# ---------------------
# Endpoint 2: Structured Profile Input
# ---------------------
@router.post("/predict", response_model=ResultResponse)
def predict_profile(student: StructuredInput):
    if predictor_service is None:
        raise HTTPException(status_code=503, detail="Predictor not initialized")

    try:
        preprocessor = StudentProfilePreprocessor(strict=True, auto_clip=False, raise_http=True)
        processed = preprocessor.process(student.dict())

        # Step 1: Prepare input vector
        input_vector = [[processed[f"score_{i}"] for i in range(1, 6)]]

        # Step 2: Get model prediction (returns list of PredictionResponse)
        prediction_result = predictor_service.predict(input_vector)[0]  # returns dict with label, confidence

        # Step 3: Compute total or average score (optional)
        avg_score = sum(processed[f"score_{i}"] for i in range(1, 6)) / 5

        return {
            "label": prediction_result["label"],
            "confidence": prediction_result["confidence"],
            "user_id": processed.get("user_id", "anonymous"),
            "score": avg_score
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Internal server error")
