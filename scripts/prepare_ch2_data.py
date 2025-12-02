import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "challenge2"

def main():
    input_file = DATA_DIR / "Dataset_Challenge_2.xlsx"
    df = pd.read_excel(input_file)

    # Columns: English Source, MT System, Post-Edit Text, Nature of Change/Comments

    # For simplicity, create a quality score based on edit distance ratio between MT System and Post-Edit Text
    # A very rough proxy for quality
    
    import editdistance

    def compute_score(row):
        mt = row['MT System']
        pe = row['Post-Edit Text']
        dist = editdistance.eval(mt, pe)
        max_len = max(len(mt), len(pe))
        if max_len == 0:
            return 1.0
        return 1 - dist / max_len

    df['quality_score'] = df.apply(compute_score, axis=1)

    # Convert quality_score to a classification label: good (1) if >0.8 else bad (0)
    df['quality_label'] = (df['quality_score'] > 0.8).astype(int)

    # Select needed columns and rename for simplicity
    df_processed = df[['English Source', 'MT System', 'Post-Edit Text', 'quality_label']].rename(
        columns={
            'English Source': 'src',
            'MT System': 'mt',
            'Post-Edit Text': 'pe',
            'quality_label': 'label'
        }
    )

    # Train/test split
    train_df, test_df = train_test_split(df_processed, test_size=0.2, random_state=42)

    # Save
    train_path = DATA_DIR / "train_qe.tsv"
    test_path = DATA_DIR / "test_qe.tsv"
    train_df.to_csv(train_path, sep='\t', index=False)
    test_df.to_csv(test_path, sep='\t', index=False)

    print(f"Train and test data saved to {train_path} and {test_path}")

if __name__ == "__main__":
    main()
