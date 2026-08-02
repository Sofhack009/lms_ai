from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
from typing import Optional
from datetime import datetime
import pandas as pd
import os
import pickle
import glob
from io import BytesIO

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

router = APIRouter()

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


# ---------------------
# PREDICT SCHEMA
# ---------------------
class PredictionInput(BaseModel):
    weighted_score: float


# ---------------------
# TRAIN ENDPOINT
# ---------------------
@router.post("/train")
async def train_model(
    file: Optional[UploadFile] = File(None),
    dataset_path: Optional[str] = Form(None)
):
    if not file and not dataset_path:
        raise HTTPException(status_code=400, detail="Provide a CSV or Excel file, or dataset_path.")

    try:
        # Load dataset
        if file:
            if file.filename.endswith(".xlsx"):
                df = pd.read_excel(BytesIO(await file.read()))
            elif file.filename.endswith(".csv"):
                contents = await file.read()
                df = pd.read_csv(BytesIO(contents))
            else:
                raise HTTPException(status_code=400, detail="Unsupported file format. Use .csv or .xlsx")
        else:
            df = pd.read_excel(dataset_path) if dataset_path.endswith(".xlsx") else pd.read_csv(dataset_path)

        if df.empty:
            raise HTTPException(status_code=400, detail="Dataset is empty or invalid.")

        # Use 'Weighted Score' and 'Profile Category'
        if 'Weighted Score' not in df.columns or 'Profile Category' not in df.columns:
            raise HTTPException(status_code=400, detail="Required columns missing in dataset.")

        X = df[['Weighted Score']]
        y = df['Profile Category']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        model = LogisticRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        # Save model
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = os.path.join(MODEL_DIR, f"model_{timestamp}.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(model, f)

        return {
            "message": "Model trained successfully.",
            "model_version": f"model_{timestamp}.pkl",
            "accuracy": acc,
            "timestamp": timestamp
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")


# ---------------------
# PREDICT ENDPOINT
# ---------------------
@router.post("/predict")
async def predict_category(input_data: PredictionInput):
    try:
        model_files = glob.glob(os.path.join(MODEL_DIR, "model_*.pkl"))
        if not model_files:
            raise HTTPException(status_code=404, detail="No trained model found.")

        latest_model = max(model_files, key=os.path.getctime)

        with open(latest_model, "rb") as f:
            model = pickle.load(f)

        prediction = model.predict([[input_data.weighted_score]])[0]

        return {
            "prediction": prediction,
            "model_used": os.path.basename(latest_model)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
