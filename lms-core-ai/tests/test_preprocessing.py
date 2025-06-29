from fastapi import HTTPException
import pytest
from ss.lms.core.preprocess.preprocessor import StudentProfilePreprocessor

def test_valid_profile_input():
    pre = StudentProfilePreprocessor()
    result = pre.process({"score_1": 80, "score_2": 70, "score_3": 90, "score_4": 75, "score_5": 85})
    assert result["total_score"] == 400.0

def test_missing_score():
    data = {"score_1": 80, "score_2": 70}
    with pytest.raises(HTTPException):
        StudentProfilePreprocessor().process(data)

def test_invalid_type():
    data = {"score_1": 80, "score_2": "eighty", "score_3": 90, "score_4": 75, "score_5": 85}
    with pytest.raises(HTTPException):
        StudentProfilePreprocessor().process(data)

def test_out_of_range_strict():
    data = {f"score_{i}": 120 for i in range(1, 6)}
    with pytest.raises(HTTPException):
        StudentProfilePreprocessor(strict=True, auto_clip=False).process(data)

def test_out_of_range_autoclip():
    data = {f"score_{i}": 120 for i in range(1, 6)}
    result = StudentProfilePreprocessor(auto_clip=True).process(data)
    assert result["total_score"] == 500.0

def test_min_max_boundaries():
    data = {f"score_{i}": (0 if i % 2 == 0 else 100) for i in range(1, 6)}
    result = StudentProfilePreprocessor().process(data)
    assert result["total_score"] == 300.0

def test_raise_non_http():
    data = {"score_1": 80, "score_2": 70}
    pre = StudentProfilePreprocessor(raise_http=False)
    with pytest.raises(ValueError):
        pre.process(data)
