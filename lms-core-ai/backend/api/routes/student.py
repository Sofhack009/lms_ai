"""
Student profiling and analysis endpoints.
"""
from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks
from typing import Dict, List, Optional, Any
from pydantic import BaseModel
import logging
from datetime import datetime

from ...core.config import settings
from ...services.student.profiling import StudentProfiler
from ...services.student.feedback import FeedbackGenerator

# Initialize router
router = APIRouter()
logger = logging.getLogger(__name__)

# Initialize services
profiler = StudentProfiler()
feedback_generator = FeedbackGenerator()

# Pydantic models
class StudentBase(BaseModel):
    name: str
    email: str
    grade: str
    learning_style: Optional[str] = None
    interests: Optional[List[str]] = None

class StudentCreate(StudentBase):
    pass

class Student(StudentBase):
    id: int
    created_at: datetime
    updated_at: datetime

    class Config:
        orm_mode = True

# Mock database
students_db = {}
student_id_counter = 1

class StudentProfileRequest(BaseModel):
    """
    Request model for student profiling.
    """
    student_id: str
    features: Dict[str, float]
    text_data: Optional[str] = None
    include_feedback: bool = False

class StudentProfileResponse(BaseModel):
    """
    Response model for student profiling.
    """
    student_id: str
    profile_category: str
    confidence_score: float
    key_insights: List[str]
    recommendations: List[str]
    feedback: Optional[str] = None

class BatchProfileRequest(BaseModel):
    """
    Request model for batch student profiling.
    """
    students: List[StudentProfileRequest]

class BatchProfileResponse(BaseModel):
    """
    Response model for batch student profiling.
    """
    profiles: List[StudentProfileResponse]
    summary: Dict[str, Any]

@router.post("/", response_model=Student)
async def create_student(student: StudentCreate):
    global student_id_counter
    student_id = student_id_counter
    student_id_counter += 1
    
    now = datetime.utcnow()
    db_student = Student(
        id=student_id,
        created_at=now,
        updated_at=now,
        **student.dict()
    )
    students_db[student_id] = db_student
    logger.info(f"Created student with ID {student_id}: {db_student.dict()}")
    logger.info(f"Current students in DB: {list(students_db.keys())}")
    return db_student

@router.get("/", response_model=List[Student])
async def get_students(skip: int = 0, limit: int = 100):
    logger.info(f"Getting students. Current DB state: {list(students_db.keys())}")
    students = list(students_db.values())[skip : skip + limit]
    logger.info(f"Returning {len(students)} students")
    return students

@router.get("/{student_id}", response_model=Student)
async def get_student(student_id: int):
    logger.info(f"Getting student {student_id}. Current DB state: {list(students_db.keys())}")
    if student_id not in students_db:
        logger.warning(f"Student {student_id} not found in database")
        raise HTTPException(status_code=404, detail="Student not found")
    return students_db[student_id]

@router.put("/{student_id}", response_model=Student)
async def update_student(student_id: int, student: StudentCreate):
    if student_id not in students_db:
        raise HTTPException(status_code=404, detail="Student not found")
    
    db_student = students_db[student_id]
    update_data = student.dict(exclude_unset=True)
    for field, value in update_data.items():
        setattr(db_student, field, value)
    db_student.updated_at = datetime.utcnow()
    
    return db_student

@router.delete("/{student_id}")
async def delete_student(student_id: int):
    if student_id not in students_db:
        raise HTTPException(status_code=404, detail="Student not found")
    del students_db[student_id]
    return {"message": "Student deleted successfully"}

@router.post("/profile", response_model=StudentProfileResponse)
async def profile_student(
    request: StudentProfileRequest,
    background_tasks: BackgroundTasks
) -> StudentProfileResponse:
    """
    Profile a single student using both neural network and LLM analysis.
    """
    try:
        # Get neural network profile
        nn_profile = await profiler.get_neural_profile(
            student_id=request.student_id,
            features=request.features
        )
        
        # Get LLM insights if text data is provided
        llm_insights = []
        if request.text_data and settings.ENABLE_LLM_FEATURES:
            llm_insights = await profiler.get_llm_insights(
                student_id=request.student_id,
                text_data=request.text_data
            )
        
        # Generate feedback if requested
        feedback = None
        if request.include_feedback and settings.ENABLE_LLM_FEATURES:
            feedback = await feedback_generator.generate_feedback(
                student_id=request.student_id,
                profile=nn_profile,
                insights=llm_insights
            )
        
        # Store profile in background
        background_tasks.add_task(
            profiler.store_profile,
            student_id=request.student_id,
            profile=nn_profile,
            insights=llm_insights
        )
        
        return StudentProfileResponse(
            student_id=request.student_id,
            profile_category=nn_profile["category"],
            confidence_score=nn_profile["confidence"],
            key_insights=llm_insights,
            recommendations=nn_profile["recommendations"],
            feedback=feedback
        )
    
    except Exception as e:
        logger.error(f"Error profiling student {request.student_id}: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error profiling student: {str(e)}"
        )

@router.post("/profile/batch", response_model=BatchProfileResponse)
async def profile_students_batch(
    request: BatchProfileRequest,
    background_tasks: BackgroundTasks
) -> BatchProfileResponse:
    """
    Profile multiple students in batch mode.
    """
    try:
        profiles = []
        for student_request in request.students:
            profile = await profile_student(student_request, background_tasks)
            profiles.append(profile)
        
        # Generate batch summary
        summary = await profiler.generate_batch_summary(profiles)
        
        return BatchProfileResponse(
            profiles=profiles,
            summary=summary
        )
    
    except Exception as e:
        logger.error(f"Error in batch profiling: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error in batch profiling: {str(e)}"
        )

@router.get("/profile/{student_id}", response_model=StudentProfileResponse)
async def get_student_profile(student_id: str) -> StudentProfileResponse:
    """
    Retrieve a student's profile from storage.
    """
    try:
        profile = await profiler.get_stored_profile(student_id)
        if not profile:
            raise HTTPException(
                status_code=404,
                detail=f"Profile not found for student {student_id}"
            )
        return profile
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving profile for student {student_id}: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving profile: {str(e)}"
        )

@router.get("/profiles/summary", response_model=Dict[str, Any])
async def get_profiles_summary(
    category: Optional[str] = None,
    min_confidence: float = 0.0
) -> Dict[str, Any]:
    """
    Get summary statistics of student profiles.
    """
    try:
        return await profiler.get_profiles_summary(
            category=category,
            min_confidence=min_confidence
        )
    
    except Exception as e:
        logger.error(f"Error generating profiles summary: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error generating summary: {str(e)}"
        ) 