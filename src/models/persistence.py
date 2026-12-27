
from pathlib import Path
import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"


def save_model(model, filename: str = "credit_risk_model.joblib") -> Path:
    """Save a trained model pipeline to disk."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / filename
    joblib.dump(model, model_path)

    return model_path


def load_model(filename: str = "credit_risk_model.joblib"):
    """Load a previously saved model pipeline."""

    model_path = MODEL_DIR / filename

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    return joblib.load(model_path)
