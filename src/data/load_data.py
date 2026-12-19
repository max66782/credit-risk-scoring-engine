from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "cs-training.csv"


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, index_col=0)
    return df


if __name__ == "__main__":
    df = load_dataset()

    print("Dataset loaded successfully!")
    print(f"Shape: {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)
    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nMissing Value Percentage:")
    print((df.isnull().mean() * 100).round(2))

    print("\nDuplicate Rows:")
    print(df.duplicated().sum())

    print("\nTarget Distribution:")
    print(df["SeriousDlqin2yrs"].value_counts())

    print("\nTarget Distribution (%):")
    print(
        (df["SeriousDlqin2yrs"].value_counts(normalize=True) * 100)
        .round(2)
    )