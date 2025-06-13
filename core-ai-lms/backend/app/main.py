from fastapi import FastAPI
from app.routers import session, profiling  # ✅ FIXED import
from app.config import settings

app = FastAPI(title=settings.PROJECT_NAME)

app.include_router(session.router, prefix="/session")
app.include_router(profiling.router, prefix="/profiling")

@app.get("/")
def root():
    return {"message": f"{settings.PROJECT_NAME} is live!"}
