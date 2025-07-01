"""
Main FastAPI application for the LMS AI Core system.
"""
import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import logging
from typing import List
import uvicorn
from pydantic import BaseModel
import json
from datetime import datetime
from backend.api.routes import student_router, content_router, training_router, predictor_router, predictor, model_version
from backend.api.routes.model import router as model_router
from backend.core.config import settings

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('backend_debug.log')
    ]
)
logger = logging.getLogger('LMSBackend')

# Initialize FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    description="AI-powered Learning Management System API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(student_router, prefix=f"{settings.API_V1_STR}/student", tags=["student"])
app.include_router(content_router, prefix=f"{settings.API_V1_STR}/content", tags=["content"])
app.include_router(training_router, prefix=f"{settings.API_V1_STR}/training", tags=["training"])
app.include_router(predictor_router, prefix=f"{settings.API_V1_STR}/predict", tags=["predictor"])
app.include_router(model_router, prefix=f"{settings.API_V1_STR}/model", tags=["model"])
app.include_router(predictor.router, prefix="/predictor")
app.include_router(model_version.router, prefix=f"{settings.API_V1_STR}/model/version", tags=["model_version"])

# Utility to load JSON files
def load_json_file(filename: str) -> dict:
    try:
        path = os.path.join(Path(__file__).parent.parent, 'dataset', filename)
        logger.debug(f"Loading file from: {path}")
        with open(path, 'r') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Error loading {filename}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error loading {filename}")

# Load data
ml_responses = load_json_file('ml_model_responses.json')
learning_paths = load_json_file('learning_paths.json')

# Request schemas
class ProfileRequest(BaseModel):
    name: str
    responses: List[str]
    timestamp: str

class LearningPathRequest(BaseModel):
    profile_type: str

# Endpoints
@app.get("/")
async def root():
    logger.debug("Root endpoint accessed")
    return {"message": "LMS Backend API is running"}

@app.get("/health")
async def health_check():
    return {"status": "ok", "time": datetime.utcnow().isoformat()}

@app.post("/api/profile/analyze")
async def analyze_profile(profile: ProfileRequest):
    logger.debug(f"Profile analysis request: {profile.dict()}")
    try:
        profile_type = determine_profile_type(len(profile.responses))
        ml_analysis = ml_responses['model_responses']['profile_analysis'][profile_type]
        return {
            "profile_type": profile_type,
            "ml_analysis": ml_analysis,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error analyzing profile: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/learning-path/generate")
async def generate_learning_path(request: LearningPathRequest):
    logger.debug(f"Generate learning path for: {request.profile_type}")
    try:
        path_data = learning_paths['learning_paths'][request.profile_type]
        return {
            "path_data": path_data,
            "generated_at": datetime.now().isoformat()
        }
    except KeyError:
        raise HTTPException(status_code=400, detail="Invalid profile type")
    except Exception as e:
        logger.error(f"Error generating path: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# Profile type logic
PROFILE_THRESHOLDS = {
    "Basic Learner": (0, 1),
    "Good Learner": (2, 3),
    "Intermediate Learner": (4, 4),
    "Expert Learner": (5, float('inf'))
}

def determine_profile_type(response_count: int) -> str:
    for profile, (low, high) in PROFILE_THRESHOLDS.items():
        if low <= response_count <= high:
            return profile
    return "Unknown"

# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException) -> JSONResponse:
    logger.error(f"HTTP error: {exc.detail}")
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

@app.exception_handler(Exception)
async def general_exception_handler(request, exc: Exception) -> JSONResponse:
    logger.error(f"Unhandled error: {str(exc)}", exc_info=True)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})

# Run server
if __name__ == "__main__":
    # Change to the directory of this file
    os.chdir(Path(__file__).parent)
    logger.info("Starting LMS Backend API")
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=5000,
        reload=settings.DEBUG
    )
