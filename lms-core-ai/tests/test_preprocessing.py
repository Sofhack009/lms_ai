import pytest
from fastapi import HTTPException
from ss.lms.core.preprocess.preprocessor import StudentProfilePreprocessor

# -----------------------------
# Fixtures and setup
# -----------------------------

# Fixture to initialize the preprocessor with strict validation (range enforcement) and no auto-clipping
@pytest.fixture
def preprocessor():
    return StudentProfilePreprocessor(strict=True, auto_clip=False, raise_http=False)

# Fixture to provide a sample valid input dictionary
@pytest.fixture
def valid_input():
    return {
        "score_1": 85,
        "score_2": 90,
        "score_3": 78,
        "score_4": 88,
        "score_5": 95
    }

# -----------------------------
# Test Cases
# -----------------------------

# Test that valid input passes without raising any errors and returns a total score
def test_valid_input_passes(preprocessor, valid_input):
    result = preprocessor.process(valid_input)
    assert isinstance(result, dict)
    assert result["total_score"] == sum(valid_input.values())

# Test that missing a required input field raises a ValueError
def test_missing_input_field(preprocessor, valid_input):
    del valid_input["score_3"]  # Remove one score to simulate missing input
    with pytest.raises(ValueError, match="Missing field: score_3"):
        preprocessor.process(valid_input)

# Test that a score above the allowed range raises a ValueError
def test_out_of_range_input(preprocessor, valid_input):
    valid_input["score_2"] = 150  # Out-of-range value
    with pytest.raises(ValueError, match="score_2 out of range"):
        preprocessor.process(valid_input)

# Test that non-numeric input raises a ValueError
def test_non_numeric_input(preprocessor, valid_input):
    valid_input["score_4"] = "high"  # Invalid type
    with pytest.raises(ValueError, match="score_4 must be a number"):
        preprocessor.process(valid_input)

# Test that total score is calculated correctly
def test_total_score_calculation(preprocessor, valid_input):
    result = preprocessor.process(valid_input)
    expected = round(sum(valid_input.values()), 2)
    assert result["total_score"] == expected

# -----------------------------
# Optional: Test auto-clip behavior when strict=False and auto_clip=True
# -----------------------------

def test_autoclip_behavior():
    # Preprocessor configured to clip values instead of raising errors
    p = StudentProfilePreprocessor(strict=False, auto_clip=True, raise_http=False)
    sample = {
        "score_1": -10,   # Will be clipped to 0
        "score_2": 150,   # Will be clipped to 100
        "score_3": 50,
        "score_4": 105,   # Will be clipped to 100
        "score_5": 0
    }
    result = p.process(sample)
    assert result["score_1"] == 0
    assert result["score_2"] == 100
    assert result["score_4"] == 100
    # Confirm total score is correctly calculated after clipping
    assert result["total_score"] == round(sum(result[f"score_{i}"] for i in range(1, 6)), 2)
