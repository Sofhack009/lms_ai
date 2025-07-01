from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from typing import List, Optional
from pydantic import BaseModel
from datetime import datetime
import pandas as pd
import os
from io import StringIO

# Replace this with actual import path to your Trainer
from backend.app.core.trainer import Trainer  



router = APIRouter()

# Pydantic models
class LearningPathBase(BaseModel):
    title: str
    description: str
    target_grade: str
    prerequisites: List[str]
    content_ids: List[int]
    estimated_duration: int  # in hours

class LearningPathCreate(LearningPathBase):
    pass

class LearningPath(LearningPathBase):
    id: int
    created_at: datetime
    updated_at: datetime
    enrolled_students: int = 0
    completion_rate: float = 0.0

    class Config:
     from_attributes = True  # For Pydantic v2+


class TrainingProgress(BaseModel):
    student_id: int
    learning_path_id: int
    completed_content: List[int]
    current_content_id: Optional[int]
    progress_percentage: float
    last_activity: datetime

# Mock databases
learning_paths_db = {}
learning_path_id_counter = 1
training_progress_db = {}

# ---------------------------
# Learning Path Endpoints
# ---------------------------

@router.post("/paths", response_model=LearningPath)
async def create_learning_path(path: LearningPathCreate):
    global learning_path_id_counter
    path_id = learning_path_id_counter
    learning_path_id_counter += 1
    
    now = datetime.utcnow()
    db_path = LearningPath(
        id=path_id,
        created_at=now,
        updated_at=now,
        **path.dict()
    )
    learning_paths_db[path_id] = db_path
    return db_path

@router.get("/paths", response_model=List[LearningPath])
async def get_learning_paths(
    skip: int = 0,
    limit: int = 100,
    target_grade: Optional[str] = None
):
    paths = list(learning_paths_db.values())
    if target_grade:
        paths = [p for p in paths if p.target_grade == target_grade]
    return paths[skip : skip + limit]

@router.get("/paths/{path_id}", response_model=LearningPath)
async def get_learning_path(path_id: int):
    if path_id not in learning_paths_db:
        raise HTTPException(status_code=404, detail="Learning path not found")
    return learning_paths_db[path_id]

@router.put("/paths/{path_id}", response_model=LearningPath)
async def update_learning_path(path_id: int, path: LearningPathCreate):
    if path_id not in learning_paths_db:
        raise HTTPException(status_code=404, detail="Learning path not found")
    
    db_path = learning_paths_db[path_id]
    update_data = path.dict(exclude_unset=True)
    for field, value in update_data.items():
        setattr(db_path, field, value)
    db_path.updated_at = datetime.utcnow()
    
    return db_path

@router.delete("/paths/{path_id}")
async def delete_learning_path(path_id: int):
    if path_id not in learning_paths_db:
        raise HTTPException(status_code=404, detail="Learning path not found")
    del learning_paths_db[path_id]
    return {"message": "Learning path deleted successfully"}

# ---------------------------
# Enrollment & Progress
# ---------------------------

@router.post("/enroll/{student_id}/{path_id}")
async def enroll_student(student_id: int, path_id: int):
    if path_id not in learning_paths_db:
        raise HTTPException(status_code=404, detail="Learning path not found")
    
    progress_key = f"{student_id}_{path_id}"
    if progress_key not in training_progress_db:
        training_progress_db[progress_key] = TrainingProgress(
            student_id=student_id,
            learning_path_id=path_id,
            completed_content=[],
            current_content_id=None,
            progress_percentage=0.0,
            last_activity=datetime.utcnow()
        )
    
    learning_paths_db[path_id].enrolled_students += 1
    return {"message": "Student enrolled successfully"}

@router.get("/progress/{student_id}/{path_id}", response_model=TrainingProgress)
async def get_student_progress(student_id: int, path_id: int):
    progress_key = f"{student_id}_{path_id}"
    if progress_key not in training_progress_db:
        raise HTTPException(status_code=404, detail="No progress found for this student and learning path")
    return training_progress_db[progress_key]

@router.put("/progress/{student_id}/{path_id}")
async def update_student_progress(
    student_id: int,
    path_id: int,
    completed_content_id: int
):
    progress_key = f"{student_id}_{path_id}"
    if progress_key not in training_progress_db:
        raise HTTPException(status_code=404, detail="No progress found for this student and learning path")
    
    progress = training_progress_db[progress_key]
    if completed_content_id not in progress.completed_content:
        progress.completed_content.append(completed_content_id)
        progress.last_activity = datetime.utcnow()
        
        total_content = len(learning_paths_db[path_id].content_ids)
        progress.progress_percentage = (len(progress.completed_content) / total_content) * 100
        
        path = learning_paths_db[path_id]
        path.completion_rate = sum(
            p.progress_percentage for p in training_progress_db.values()
            if p.learning_path_id == path_id
        ) / path.enrolled_students if path.enrolled_students > 0 else 0
    
    return {"message": "Progress updated successfully"}

# ---------------------------
# 🚀 New: Train Model Endpoint
# ---------------------------

@router.post("/train")
async def train_model(
    file: Optional[UploadFile] = File(None),
    dataset_path: Optional[str] = Form(None)
):
    if not file and not dataset_path:
        raise HTTPException(status_code=400, detail="Provide a CSV file or dataset_path.")

    try:
        if file:
            contents = await file.read()
            df = pd.read_csv(StringIO(contents.decode()))
        else:
            if not os.path.exists(dataset_path):
                raise HTTPException(status_code=400, detail="Dataset path does not exist.")
            df = pd.read_csv(dataset_path)

        if df.empty:
            raise HTTPException(status_code=400, detail="Dataset is empty or invalid.")

        trainer = Trainer()
        accuracy = trainer.train(df)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_dir = "models"
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, f"model_{timestamp}.pkl")
        trainer.save_model(model_path)

        return {
            "message": "Model trained successfully.",
            "model_version": f"model_{timestamp}.pkl",
            "accuracy": accuracy,
            "timestamp": timestamp
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")
