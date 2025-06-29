from fastapi import FastAPI
from backend.app.routers import session, profiling   # ✅ FIXED import
from backend.api.routes import content, student, training, predictor  # ← Include predictor
from backend.app.config import settings
from backend.api.routes import student, content, predictor, training, model
from backend.api.routes import predictor  # ← Import predictor router
app = FastAPI(title=settings.PROJECT_NAME)

# Register routes

app.include_router(session.router, prefix="/session")
app.include_router(profiling.router, prefix="/profiling")
app.include_router(content.router, prefix="/content")
app.include_router(student.router, prefix="/student")
app.include_router(training.router, prefix="/training")
app.include_router(predictor.router, prefix="/predict")  # ✅ this works now
app.include_router(student.router, prefix="/api/student", tags=["student"])
app.include_router(content.router, prefix="/api/content", tags=["content"])
app.include_router(predictor.router, prefix="/api/predictor", tags=["predictor"])
app.include_router(training.router, prefix="/api/training", tags=["training"])
app.include_router(model.router, prefix="/api/model", tags=["model"])

@app.get("/")
def root():
    return {"message": f"{settings.PROJECT_NAME} is live!"}