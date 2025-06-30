# author: Anushka
"""Defines Pydantic schemas for validating and structuring API request and response data."""

from pydantic import BaseModel, Field
from typing import Literal


class StructuredInput(BaseModel):
    age: int = Field(..., ge=5, le=100, description="Age of the student (5–100)")
    gender: Literal['Male', 'Female', 'Other'] = Field(..., description="Gender of the student")
    cgpa: float = Field(..., ge=0.0, le=10.0, description="Current CGPA (0.0–10.0)")
    interest_math: int = Field(..., ge=1, le=5, description="Interest in Math (1–5 scale)")
    interest_science: int = Field(..., ge=1, le=5, description="Interest in Science (1–5 scale)")
    interest_literature: int = Field(..., ge=1, le=5, description="Interest in Literature (1–5 scale)")
    preferred_study_time: Literal['Morning', 'Afternoon', 'Evening', 'Night'] = Field(..., description="Preferred study time")
    hours_studied_daily: float = Field(..., ge=0.0, le=24.0, description="Average study hours per day")
    internet_access: bool = Field(..., description="Whether the student has regular internet access")
    attention_span: int = Field(..., ge=1, le=10, description="Attention span on a scale of 1–10")
    part_time_job: bool = Field(..., description="Whether the student works part-time")
    parental_support: int = Field(..., ge=1, le=5, description="Parental support level (1–5)")
    social_interaction: int = Field(..., ge=1, le=5, description="Frequency of social interaction (1–5)")
    extracurriculars: Literal['None', 'Sports', 'Music', 'Art', 'Coding'] = Field(..., description="Primary extracurricular activity")
    weekly_screen_time: float = Field(..., ge=0.0, le=168.0, description="Screen time in hours per week")
    sleep_hours: float = Field(..., ge=0.0, le=24.0, description="Average sleep hours per night")
    device_usage: Literal['Laptop', 'Tablet', 'Mobile', 'Shared'] = Field(..., description="Primary device used for studying")
    academic_goal: Literal['Higher Studies', 'Job', 'Entrepreneurship', 'Undecided'] = Field(..., description="Academic/career goal")
    test_anxiety_level: int = Field(..., ge=1, le=10, description="Test anxiety level (1–10)")
    commute_time: float = Field(..., ge=0.0, le=5.0, description="Daily commute time to school in hours")


class ResultResponse(BaseModel):
    prediction: str = Field(..., description="Predicted suitable subject or category")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score (0.0–1.0)")

class ScoreOnlyInput(BaseModel):
    score_1: float
    score_2: float
    score_3: float
    score_4: float
    score_5: float
