from fastapi import APIRouter, HTTPException
from ss.lms.core.eda.student_profile_eda import StudentResponseEDA
import logging
from pathlib import Path
import pandas as pd

router = APIRouter()
logger = logging.getLogger(__name__)

@router.post("/train", status_code=200)
async def train_model():
    """
    A dummy training endpoint that reads a data file and returns the row count.
    """
    try:
        # This file is in lms-core-ai/backend/api/routes/
        # The data is in lms-core-ai/dataset/raw/
        current_file_path = Path(__file__)
        project_root = current_file_path.parent.parent.parent.parent
        data_file_path = project_root / "dataset" / "raw" / "Stundent_Response_Sheet.xlsx"

        if not data_file_path.exists():
            raise HTTPException(status_code=404, detail=f"Data file not found at {data_file_path}")

        df = pd.read_excel(data_file_path)
        row_count = len(df.index)

        message = f"Training is done on {row_count} records."
        return {"message": message}

    except Exception as e:
        logger.exception("An error occurred during the training simulation.")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/eda", status_code=200)
def perform_eda():
    """
    Triggers the EDA process on the student response data and returns
    a statistical analysis report.
    """
    try:
        # Construct path relative to this file's location to be more robust
        # __file__ -> backend/api/routes/model.py
        # .parent -> backend/api/routes
        # .parent -> backend/api
        # .parent -> backend
        # .parent -> lms-core-ai
        base_path = Path(__file__).parent.parent.parent.parent
        raw_path = base_path / 'dataset/raw/Stundent_Response_Sheet.xlsx'
        processed_path = base_path / 'dataset/processed/weighted_scores.xlsx'

        logger.info(f"Attempting to load raw data from: {raw_path}")
        
        eda = StudentResponseEDA(raw_data_path=str(raw_path), processed_data_path=str(processed_path))

        # Run the analysis and get the report
        report = eda.run_and_get_stats()

        if report is None:
            raise HTTPException(status_code=500, detail="Failed to generate EDA report. Check logs for details.")

        logger.info("Successfully generated EDA report.")
        return report

    except FileNotFoundError:
        logger.error(f"Raw data file not found. Please ensure it exists at the correct path.")
        raise HTTPException(status_code=404, detail=f"Raw data file not found. Check server logs for the path.")
    except Exception as e:
        logger.exception("An unexpected error occurred during EDA processing.")
        raise HTTPException(status_code=500, detail=str(e)) 