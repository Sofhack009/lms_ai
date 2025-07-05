
from ss.lms.core.preprocess import feature_engineering
from ss.lms.core.preprocess.feature_engineering import FeatureEngineer

@router.post("/transform")
def transform_features(request: StructuredInput):
    X = np.array(request.features)
    transformed = feature_engineer.transform(X).tolist()
    return {"transformed_features": transformed}
