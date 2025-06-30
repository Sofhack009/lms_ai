from pydantic import BaseModel
from typing import Optional

class SessionResponse(BaseModel):
    session_id: str
    status: str
    label: str
    confidence: float
    user_id: Optional[str] = None
    score: Optional[float] = None

class ResultResponse(BaseModel):
    user_id: str
    score: float

class UserBase(BaseModel):
    username: str
    email: str
    full_name: str | None = None