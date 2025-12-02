import pandas as pd
from pathlib import Path

# Set base project path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "challenge1"

def main():
    # Input Excel file
    input_file = DATA_DIR / "Dataset_Challenge_1.xlsx"

    # Read Excel (requires openpyxl)
    df = pd.read_excel(input_file)

    # Ensure column names match the PDF description:
    # "English Source" and "Reference Translation"
    df = df.rename(columns={
        "English Source": "src",
        "Reference Translation": "tgt"
    })

    # Drop rows with missing values
    df = df.dropna(subset=["src", "tgt"]).reset_index(drop=True)

    # Very simple split: 80% train, 10% dev, 10% test (software-domain)
    n = len(df)
    train_end = int(0.8 * n)
    dev_end = int(0.9 * n)

    df_train = df.iloc[:train_end]
    df_dev = df.iloc[train_end:dev_end]
    df_test_sw = df.iloc[dev_end:]

    # Save TSV files
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    train_path = DATA_DIR / "train_software_en_nl.tsv"
    dev_path = DATA_DIR / "dev_software_en_nl.tsv"
    test_sw_path = DATA_DIR / "test_software_en_nl.tsv"

    df_train.to_csv(train_path, sep="\t", index=False)
    df_dev.to_csv(dev_path, sep="\t", index=False)
    df_test_sw.to_csv(test_sw_path, sep="\t", index=False)

    print(f"Saved train to: {train_path}")
    print(f"Saved dev to: {dev_path}")
    print(f"Saved software test to: {test_sw_path}")

if __name__ == "__main__":
    main()
