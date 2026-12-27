
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline

from src.features.preprocessing import build_preprocessor


def build_xgb_pipeline(
    numeric_features: list[str],
    scale_pos_weight: float = 1.0,
) -> Pipeline:
    """
    Build a complete preprocessing + XGBoost pipeline.

    scale_pos_weight=1.0 creates the baseline model.
    A higher value creates a class-weighted model.
    """

    preprocessor = build_preprocessor(numeric_features)

    classifier = XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    return pipeline


def calculate_scale_pos_weight(y_train) -> float:
    """
    Calculate negative-to-positive class ratio.
    """

    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()

    if positive_count == 0:
        raise ValueError("Training data contains no positive samples.")

    return float(negative_count / positive_count)
