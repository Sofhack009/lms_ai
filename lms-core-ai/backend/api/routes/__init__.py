"""
Route handlers for Shiksha Sutram LMS API
""" 

from .student import router as student_router
from .content import router as content_router
from .training import router as training_router
from .predictor import router as predictor_router

__all__ = ['student_router', 'content_router', 'training_router', 'predictor_router'] 