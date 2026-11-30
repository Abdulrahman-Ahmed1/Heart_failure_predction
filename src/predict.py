from pathlib import Path
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "heart_failure_pipeline.joblib"

def load_model_bundle():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)

def predict_heart_disease(input_data, bundle=None):
    bundle = bundle or load_model_bundle()
    model = bundle["model"] if isinstance(bundle, dict) else bundle
    prediction = model.predict(input_data)
    probabilities = model.predict_proba(input_data)
    classes = list(model.classes_)
    return prediction, probabilities, classes
