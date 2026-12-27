
import shap
import pandas as pd


def build_explainer(model):
    """Create a SHAP TreeExplainer for a tree-based model."""
    return shap.TreeExplainer(model)


def calculate_shap_values(explainer, X):
    """Calculate SHAP values for the supplied feature data."""
    return explainer(X)


def get_global_feature_importance(shap_values) -> pd.DataFrame:
    """
    Return features ranked by mean absolute SHAP value.
    """
    importance = pd.DataFrame({
        "feature": shap_values.feature_names,
        "mean_abs_shap": abs(shap_values.values).mean(axis=0),
    })

    return importance.sort_values(
        "mean_abs_shap",
        ascending=False,
    ).reset_index(drop=True)


def get_individual_explanation(shap_values, sample_position: int) -> pd.DataFrame:
    """Return feature contributions for one prediction."""

    if not 0 <= sample_position < shap_values.values.shape[0]:
        raise IndexError("Sample position is out of range.")

    explanation = pd.DataFrame({
        "feature": shap_values.feature_names,
        "shap_value": shap_values.values[sample_position],
    })

    explanation["abs_shap"] = explanation["shap_value"].abs()

    return explanation.sort_values(
        "abs_shap",
        ascending=False,
    ).reset_index(drop=True)
