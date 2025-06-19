from fastapi import FastAPI
from pydantic import BaseModel
import tensorflow as tf
import numpy as np

class PredictRequest(BaseModel):
    features: list

app = FastAPI()
model = tf.keras.models.load_model("model_checkpoint.h5")

@app.get("/")
def root():
    return {"message": "Model Inference API is running"}


@app.get("/predict")
def predict(request: PredictRequest):
    x = np.array(request.features).reshape(1, -1)
    preds = model.predict(x)
    class_idx = np.argmax(preds, axis=1)[0]
    labels = ['A', 'B', 'C', 'D']
    return {"prediction": labels[class_idx] , }
