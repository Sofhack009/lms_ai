"""
Service initialization module for Shiksha Sutram LMS.
"""
from .student.profiler import StudentProfiler
from .content.recommender import ContentRecommender
from .feedback.generator import FeedbackGenerator

__all__ = ['StudentProfiler', 'ContentRecommender', 'FeedbackGenerator'] 