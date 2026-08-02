from pydantic import BaseModel

class SessionResponse(BaseModel):
    session_id: str
    status: str

class ResultResponse(BaseModel):
    user_id: str
    score: float

class UserBase(BaseModel):
    username: str
    email: str
    full_name: str | None = None