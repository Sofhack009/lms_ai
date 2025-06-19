"""
Backend initialization module for Shiksha Sutram LMS.
"""
from .api import student_router, content_router, training_router

__all__ = ['student_router', 'content_router', 'training_router'] 