"""
Main FastAPI application for the LMS AI Core system.
"""
import os
import sys
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import logging
from typing import Dict, Any, List
import uvicorn
from pydantic import BaseModel
import json
from datetime import datetime
from ss.lms.core.eda.base_eda import BaseEDA
import pandas as pd

# Add the project root to Python path
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Now we can import our modules
<<<<<<< HEAD
from backend.api.routes import student_router, content_router, training_router, predictor_router
=======
from backend.api.routes import student_router, content_router, training_router
from backend.api.routes.model import router as model_router
>>>>>>> ec38aca14ece14b38df240f01e7794c7b8750169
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
app.include_router(
    student_router,
    prefix=f"{settings.API_V1_STR}/student",
    tags=["student"]
)

app.include_router(
    content_router,
    prefix=f"{settings.API_V1_STR}/content",
    tags=["content"]
)

app.include_router(
    training_router,
    prefix=f"{settings.API_V1_STR}/training",
    tags=["training"]
)

app.include_router(
    predictor_router, 
    prefix=f"{settings.API_V1_STR}/predict", 
    tags=["predictor"]
)

app.include_router(
    model_router,
    prefix=f"{settings.API_V1_STR}/model",
    tags=["model"]

)

# Load mock ML model responses
def load_ml_responses():
    try:
        dataset_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'dataset', 'ml_model_responses.json')
        logger.debug(f"Loading ML responses from: {dataset_path}")
        with open(dataset_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Error loading ML responses: {str(e)}")
        raise HTTPException(status_code=500, detail="Error loading ML model data")

# Load learning paths
def load_learning_paths():
    try:
        dataset_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'dataset', 'learning_paths.json')
        logger.debug(f"Loading learning paths from: {dataset_path}")
        with open(dataset_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Error loading learning paths: {str(e)}")
        raise HTTPException(status_code=500, detail="Error loading learning paths")

# Load the data
ml_responses = load_ml_responses()
learning_paths = load_learning_paths()

class ProfileRequest(BaseModel):
    name: str
    responses: List[str]
    timestamp: str

class LearningPathRequest(BaseModel):
    profile_type: str

@app.get("/")
async def root():
    logger.debug("Root endpoint accessed")
    return {"message": "LMS Backend API is running"}

@app.post("/api/profile/analyze")
async def analyze_profile(profile: ProfileRequest):
    logger.debug(f"Profile analysis request received: {profile.dict()}")
    
    try:
        # Determine profile type based on number of responses
        response_count = len(profile.responses)
        profile_type = determine_profile_type(response_count)
        logger.debug(f"Determined profile type: {profile_type}")

        # Get ML model response for this profile type
        ml_analysis = ml_responses['model_responses']['profile_analysis'][profile_type]
        logger.debug(f"ML analysis retrieved: {ml_analysis}")

        # Prepare response
        response = {
            "profile_type": profile_type,
            "ml_analysis": ml_analysis,
            "timestamp": datetime.now().isoformat()
        }
        
        logger.info(f"Profile analysis completed for {profile.name}")
        return response

    except Exception as e:
        logger.error(f"Error in profile analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/learning-path/generate")
async def generate_learning_path(request: LearningPathRequest):
    logger.debug(f"Learning path request received for profile: {request.profile_type}")
    
    try:
        # Get learning path for the profile type
        path_data = learning_paths['learning_paths'][request.profile_type]
        logger.debug(f"Learning path retrieved: {path_data}")

        # Prepare response
        response = {
            "path_data": path_data,
            "generated_at": datetime.now().isoformat()
        }
        
        logger.info(f"Learning path generated for {request.profile_type}")
        return response

    except KeyError:
        logger.error(f"Invalid profile type: {request.profile_type}")
        raise HTTPException(status_code=400, detail="Invalid profile type")
    except Exception as e:
        logger.error(f"Error generating learning path: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

def determine_profile_type(response_count: int) -> str:
    """Determine profile type based on number of responses"""
    if response_count <= 1:
        return "Basic Learner"
    elif response_count <= 3:
        return "Good Learner"
    elif response_count == 4:
        return "Intermediate Learner"
    else:
        return "Expert Learner"

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException) -> JSONResponse:
    """
    Global HTTP exception handler.
    """
    logger.error(f"HTTP error: {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc: Exception) -> JSONResponse:
    """
    Global exception handler for unhandled exceptions.
    """
    logger.error(f"Unhandled error: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )

def main():
    # Example DataFrame
    df = pd.DataFrame({
        "A": [1, 2, None, 4],
        "B": [None, 2, 3, 4],
        "Profile Category": ["X", "Y", "X", "Z"]
    })

    eda = BaseEDA(df, label_column="Profile Category")
    eda.get_basic_info()
    eda.plot_class_distribution()
    eda.plot_missing_values()
    eda.plot_correlation_matrix()

if __name__ == "__main__":
    # Ensure we're in the correct directory
    os.chdir(Path(__file__).parent)
    logger.info("Starting LMS Backend API")
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=5000,
        reload=settings.DEBUG
    )
    main() 