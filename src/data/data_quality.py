
from load_data import load_dataset


def generate_data_quality_report():
    df = load_dataset()

    print("=" * 50)
    print("CREDIT RISK DATA QUALITY REPORT")
    print("=" * 50)

    print(f"\nDataset Shape: {df.shape}")

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Rows:")
    print(df.duplicated().sum())

    print("\nTarget Distribution:")
    print(df["SeriousDlqin2yrs"].value_counts())

    print("\nTarget Distribution (%):")
    print(
        (df["SeriousDlqin2yrs"].value_counts(normalize=True) * 100)
        .round(2)
    )


if __name__ == "__main__":
    generate_data_quality_report()
