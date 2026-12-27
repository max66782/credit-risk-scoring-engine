
import pandas as pd

from app.schemas.prediction import PredictionRequest
from src.models.persistence import load_model


DEFAULT_THRESHOLD = 0.16


def predict_credit_risk(
    borrower_data: PredictionRequest,
    model,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    """
    Generate a credit-risk prediction using a preloaded model.
    """

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    input_data = borrower_data.model_dump(by_alias=True)
    input_df = pd.DataFrame([input_data])

    probability = float(model.predict_proba(input_df)[0, 1])
    prediction = int(probability >= threshold)

    return {
        "default_probability": probability,
        "prediction": prediction,
        "risk_label": "High Risk" if prediction == 1 else "Low Risk",
        "threshold": threshold,
    }


def load_prediction_model():
    """Load the trained model from disk."""
    return load_model()
