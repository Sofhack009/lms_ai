import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List
import tensorflow as tf
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
app = FastAPI()

model = None
expected_input_dim = 6  # Update this if your model changes
labels = ['Developing', 'Proficient']  # Adjust as needed

@app.on_event("startup")
def load_model():
    global model
    model = tf.keras.models.load_model("model_checkpoint.h5")

class PredictRequest(BaseModel):
    features: List[List[float]] = Field(
        ..., example=[[6, 9, 5, 8, 8, 7]]
    )

@app.post("/predict")
def predict(request: PredictRequest):
    batch = request.features

    if not all(len(row) == expected_input_dim for row in batch):
        raise HTTPException(
            status_code=400,
            detail=f"Each row must have {expected_input_dim} features"
        )

    x = np.array(batch, dtype=np.float32)

    preds = model.predict(x)
    results = [
        {
            "prediction": labels[int(np.argmax(row))],
            "confidence": float(np.max(row))
        }
        for row in preds
    ]
    return {"results": results}
