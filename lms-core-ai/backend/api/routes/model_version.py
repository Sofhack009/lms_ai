from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse
from ss.lms.core.model.model_loader import ModelLoader

router = APIRouter()

@router.get("/model/version")
def get_model(version: int = Query(None), checkpoint_dir: str = "backend/dataset/models/checkpoints"):
    try:
        model = (
            ModelLoader.load_by_version(checkpoint_dir, version)
            if version is not None
            else ModelLoader.load_latest_model(checkpoint_dir)
        )
        return JSONResponse(content={"status": "success", "message": f"Model v{version or 'latest'} loaded."})
    except Exception as e:
        return JSONResponse(status_code=404, content={"status": "error", "message": str(e)})
