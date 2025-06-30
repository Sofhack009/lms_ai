from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, root_validator
from typing import List, Union
from backend.app.models.schema import StructuredInput
from backend.app.schemas import ResultResponse
from backend.app.services.predictor import PredictorService
from ss.lms.core.preprocess.preprocessor import StudentProfilePreprocessor
import os, traceback
import logging

# Initialize FastAPI router with a tag for automatic documentation grouping
router = APIRouter(tags=["predictor"])
logger = logging.getLogger(__name__)

# ---------------------
# Request schema for raw feature vectors (1D or 2D list of floats)
# ---------------------
class PredictRequest(BaseModel):
    features: Union[List[float], List[List[float]]] = Field(..., example=[[6, 7, 8, 5, 6]])

    # Normalize and validate incoming features using Pydantic v2's @model_validator
    @root_validator(pre=True, allow_reuse=True)
    def normalize_input(cls, values: dict):
        features = values.get("features")

        # Reject None or empty input
        if not features:
            raise ValueError("`features` cannot be empty")

        # If input is 1D (e.g. [1, 2, 3, 4, 5]), convert to batch format
        if isinstance(features[0], (float, int)):
            values["features"] = [features]
        elif isinstance(features[0], list):
            # Check each row is valid
            for row in features:
                if not all(isinstance(x, (float, int)) for x in row):
                    raise ValueError("Each feature must be numeric")
        else:
            raise ValueError("Invalid `features` format")

        return values

# ---------------------
# Response schema for predictions (label and confidence)
# ---------------------
class PredictionResponse(BaseModel):
    label: str
    confidence: float

# ---------------------
# Load config path via environment or fallback to default
# ---------------------
CONFIG_PATH = os.getenv("PREDICTOR_CONFIG_PATH", "config/config.yaml")

# ---------------------
# Initialize predictor service from config
# ---------------------
try:
    predictor_service = PredictorService(config_path=CONFIG_PATH)
except Exception as e:
    predictor_service = None
    print(f"[WARNING] PredictorService not initialized: {e}")

# ---------------------
# Health check route for readiness probe or monitoring
# ---------------------
@router.get("/health")
async def health_check():
    return {"status": "ok"}

# ---------------------
# POST endpoint for vector-based input prediction
# Accepts 1D or 2D numeric arrays
# ---------------------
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
# POST endpoint for structured profile input prediction
# Accepts domain-specific input like score_1 to score_5
# ---------------------
@router.post("/predict", response_model=ResultResponse)
def predict_profile(student: StructuredInput):
    if predictor_service is None:
        raise HTTPException(status_code=503, detail="Predictor not initialized")

    try:
        # Use the predictor service which handles preprocessing internally
        result = predictor_service.predict_from_profile(student.dict())

        # Calculate average score for UI/reporting purposes
        avg_score = sum(student.dict()[f"score_{i}"] for i in range(1, 6)) / 5

        return {
            "label": result["prediction"],
            "confidence": result["confidence"],
            "user_id": student.dict().get("user_id", "anonymous"),
            "score": avg_score
        }

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Internal server error")
# ---------------------
# End of predictor routes
# ---------------------