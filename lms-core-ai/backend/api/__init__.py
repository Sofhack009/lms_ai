"""
API initialization module for Shiksha Sutram LMS.
"""
from .routes import student_router, content_router, training_router, predictor_router

__all__ = ['student_router', 
           'content_router', 
           'training_router', 
           'predictor_router'
           ]  # Export all routes as a module