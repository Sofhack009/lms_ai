from fastapi import APIRouter
from backend.app.schemas import ResultResponse

router = APIRouter()

@router.post("/submit-answers")
def submit_answers(answers: dict):
    return {"message": "Answers submitted successfully"}

@router.get("/get-result", response_model=ResultResponse)
def get_result():
    return {"user_id": "user_1", "score": 87.5}