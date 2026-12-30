"""Serve predictions on a SageMaker endpoint. Request: {"text": "..."}"""
import json
from pathlib import Path

import joblib

MAX_LENGTH = 5000


def model_fn(model_dir):
    return joblib.load(Path(model_dir) / "model.joblib")


def input_fn(body, content_type):
    if content_type != "application/json":
        raise ValueError("Content type must be application/json")
    request = json.loads(body)
    text = request.get("text") if isinstance(request, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    if len(text) > MAX_LENGTH:
        raise ValueError(f"text must be at most {MAX_LENGTH} characters")
    return text


def predict_fn(text, model):
    probabilities = model.predict_proba([text])[0]
    best = probabilities.argmax()
    return {"category": str(model.classes_[best]), "confidence": round(float(probabilities[best]), 4)}


def output_fn(prediction, accept):
    return json.dumps(prediction), "application/json"
