"""
Author: LMS-AI Team
Description: This module is part of the ss.lms.core package for structured student modeling and prediction.
"""
import logging
from fastapi import HTTPException

class StudentProfilePreprocessor:
    """
    Validates and cleans student profile input before inference.

    Ensures:
    - Required fields are present
    - All values are numeric
    - Values are in range [0, 100]
    - Computes total score
    
    Parameters:
    - strict (bool): Raise on out-of-range values
    - auto_clip (bool): Clip values to 0-100 if enabled
    - raise_http (bool): Raise HTTPException for FastAPI context
    """

    def __init__(self, strict=True, auto_clip=False, raise_http=True):
        self.strict = strict
        self.auto_clip = auto_clip
        self.raise_http = raise_http
        self.fields = [f"score_{i}" for i in range(1, 6)]
        self.logger = logging.getLogger(__name__)

    def _raise(self, message):
        if self.raise_http:
            raise HTTPException(status_code=400, detail=message)
        raise ValueError(message)

    def process(self, data: dict) -> dict:
        """
        Validate and clean input dictionary with 5 scores.

        Args:
            data (dict): Input dict with keys like 'score_1' to 'score_5'

        Returns:
            dict: Cleaned data + total_score
        """
        processed = {}

        for field in self.fields:
            if field not in data:
                self._raise(f"Missing field: {field}")

            val = data[field]
            if not isinstance(val, (int, float)):
                self._raise(f"{field} must be a number, got {type(val)}")

            if not 0 <= val <= 100:
                if self.auto_clip:
                    self.logger.warning(f"Clipping out-of-range value for {field}: {val}")
                    val = max(0, min(val, 100))
                elif self.strict:
                    self._raise(f"{field} out of range [0, 100]: {val}")

            processed[field] = float(val)

        processed["total_score"] = round(sum(processed.values()), 2)
        self.logger.info(f"Validated profile scores: {processed}")
        return processed

