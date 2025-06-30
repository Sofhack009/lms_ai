# backend/app/routers/profiling.py

from fastapi import APIRouter
from backend.app.models.schema import StructuredInput, ResultResponse

router = APIRouter()

@router.post("/submit-answers")
def submit_answers(answers: StructuredInput):
    # For now, just echo back the validated input
    return {"message": "Answers submitted successfully", "data": answers.dict()}

@router.get("/get-result", response_model=ResultResponse)
def get_result():
    return {"user_id": "user_1", "score": 87.5}
