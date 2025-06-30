from fastapi import APIRouter
from backend.app.schemas import SessionResponse


router = APIRouter()

@router.post("/start-session", response_model=SessionResponse)
def start_session():
    return {"session_id": "abc123", "status": "started"}