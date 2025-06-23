from fastapi import FastAPI
from app.routers import session, profiling  # ✅ FIXED import
from backend.api.routes import content, student, training, predictor  # ← Include predictor
from app.config import settings

app = FastAPI(title=settings.PROJECT_NAME)

# Register routes
app.include_router(session.router, prefix="/session")
app.include_router(profiling.router, prefix="/profiling")
app.include_router(content.router)
app.include_router(student.router)
app.include_router(training.router)
app.include_router(predictor.router)  # ← Register new predictor module

@app.get("/")
def root():
    return {"message": f"{settings.PROJECT_NAME} is live!"}

