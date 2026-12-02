"""Data preprocessing: clean the data and create a stratified train/test split.

The dataset is already cleaned, standardised (num__*) and one-hot encoded (cat__*),
so this step only removes duplicates / unusable rows and splits the data.
The split is stratified because failures are rare (~6% of rows).
"""

from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

INTERIM_PATH = Path("data/interim/machinery.csv")
TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")

TARGET = "Failure_Within_7_Days"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    df = df.dropna(subset=[TARGET])
    # Fill any remaining gaps in features with 0 (the standardised mean / "absent" one-hot).
    feature_cols = [c for c in df.columns if c != TARGET]
    df[feature_cols] = df[feature_cols].fillna(0.0)
    df[TARGET] = df[TARGET].astype(int)
    print(f"Cleaning: {before} -> {len(df)} rows")
    return df.reset_index(drop=True)


def main():
    with open("params.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    df = clean(pd.read_csv(INTERIM_PATH))

    train, test = train_test_split(
        df,
        test_size=float(config["test_size"]),
        random_state=int(config["random_state"]),
        stratify=df[TARGET],
    )

    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)

    print(f"Train: {train.shape} (failure rate {train[TARGET].mean()*100:.2f}%)")
    print(f"Test : {test.shape} (failure rate {test[TARGET].mean()*100:.2f}%)")
    print(f"Saved to: {TRAIN_PATH.parent}")


if __name__ == "__main__":
    main()
