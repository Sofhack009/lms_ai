# backend/api/routes/predictor.py

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, root_validator
from typing import List, Union
import traceback
from backend.app.services.predictor import PredictorService

router = APIRouter(
    prefix="/predict",
    tags=["predictor"]
)

# Define request schema
class PredictRequest(BaseModel):
    features: List[Union[float, List[float]]]

    @root_validator(pre=True)
    def ensure_batch(cls, values):
        f = values.get("features")
        if f and isinstance(f[0], (float, int)):
            values["features"] = [f]
        return values

# # Initialize once at import time
# predictor_service = PredictorService()

# Same as before — now reads predictor config from YAML
predictor_service = PredictorService(config_path="config/config.yaml")


@router.get("/health")
def health_check():
    return {"status": "ok"}

@router.post("/")
def predict(request: PredictRequest):
    try:
        results = predictor_service.predict(request.features)
        return {"results": results}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
