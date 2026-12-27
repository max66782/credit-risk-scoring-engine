
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def build_preprocessor(numeric_features: list[str]) -> ColumnTransformer:
    """
    Build a preprocessing pipeline for numerical credit-risk features.

    - Imputes missing values using the median.
    - Adds missingness indicators.
    - Drops columns not explicitly selected.
    """

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features)
        ],
        remainder="drop"
    )

    return preprocessor
