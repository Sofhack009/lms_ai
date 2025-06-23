"""
FastAPI Inference Service for ML Student Profile Prediction
Located in: fastapi_app/app.py
Author: Lokesh
"""

import os
import traceback
import numpy as np
import tensorflow as tf
from typing import List, Union
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, root_validator
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

# Silence TensorFlow logging
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# FastAPI instance
app = FastAPI(
    title="LMS Profile Prediction API",
    description="Predict student profile category from structured input",
    version="1.0.0"
)

# Globals
model = None
expected_input_dim = 7  # 🔧 Must match model training input dimension
labels = ["A", "B", "C", "D"]  # Update if more classes are added


@app.on_event("startup")
def load_model():
    global model
    try:
        model = tf.keras.models.load_model("model_checkpoint.h5")
        print(f"[INFO] ✅ Model loaded successfully with input_dim = {expected_input_dim}")
    except Exception as e:
        print(f"[ERROR] ❌ Failed to load model: {e}")


class PredictRequest(BaseModel):
    features: List[Union[float, List[float]]]

    @root_validator(pre=True)
    def ensure_batch(cls, values):
        f = values.get("features")
        if f and isinstance(f[0], (float, int)):
            values["features"] = [f]
        return values


@app.post("/predict")
def predict(request: PredictRequest):
    try:
        batch = request.features

        # Validate input dimensions
        if not all(len(row) == expected_input_dim for row in batch):
            raise HTTPException(
                status_code=400,
                detail=f"Each row must have {expected_input_dim} features"
            )

        x = np.array(batch, dtype=np.float32)
        preds = model.predict(x)

        # Clean up the predictions for safe JSON output
        preds = np.nan_to_num(preds, nan=0.0, posinf=1.0, neginf=0.0)

        results = [
            {
                "prediction": labels[int(np.argmax(row))],
                "confidence": float(np.max(row))
            }
            for row in preds
        ]

        return jsonable_encoder({"results": results})

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health", tags=["health"])
def health_check():
    return {"status": "ok"}
