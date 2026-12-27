from sklearn.model_selection import train_test_split

from src.data.load_data import load_dataset
from src.models.train import build_xgb_pipeline
from src.models.persistence import save_model


TARGET_COLUMN = "SeriousDlqin2yrs"


def main():
    # Load dataset
    df = load_dataset()

    # Separate features and target
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # Stratified train-test split
    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # Build baseline model
    numeric_features = X_train.columns.tolist()

    model = build_xgb_pipeline(
        numeric_features=numeric_features,
        scale_pos_weight=1.0,
    )

    # Train model
    model.fit(X_train, y_train)

    # Save trained pipeline
    model_path = save_model(model)

    print("Model training completed successfully.")
    print(f"Training samples: {len(X_train)}")
    print(f"Model saved at: {model_path}")


if __name__ == "__main__":
    main()