"""Data ingestion: load the raw machinery dataset, validate it, store an interim copy."""

from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/raw/machinery_failure_cleaned_dataset.csv")
INTERIM_PATH = Path("data/interim/machinery.csv")

TARGET = "Failure_Within_7_Days"

REQUIRED_NUMERIC = [
    "num__Installation_Year", "num__Operational_Hours", "num__Temperature_C",
    "num__Vibration_mms", "num__Sound_dB", "num__Oil_Level_pct",
    "num__Coolant_Level_pct", "num__Power_Consumption_kW",
    "num__Last_Maintenance_Days_Ago", "num__Maintenance_History_Count",
    "num__Failure_History_Count", "num__Error_Codes_Last_30_Days",
    "num__AI_Override_Events",
]


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {path}")
    return pd.read_csv(path)


def validate(df: pd.DataFrame) -> None:
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' is missing.")
    missing = [c for c in REQUIRED_NUMERIC if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required numeric columns: {missing}")
    if not any(c.startswith("cat__Machine_Type_") for c in df.columns):
        raise ValueError("No one-hot 'cat__Machine_Type_*' columns found.")
    if set(df[TARGET].dropna().unique()) - {0, 1}:
        raise ValueError(f"Target '{TARGET}' must be binary (0/1).")


def main():
    df = load_raw()
    validate(df)

    INTERIM_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(INTERIM_PATH, index=False)

    rate = df[TARGET].mean() * 100
    print(f"Loaded raw data: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Failure rate: {rate:.2f}% ({int(df[TARGET].sum())} positives)")
    print(f"Saved interim copy to: {INTERIM_PATH}")


if __name__ == "__main__":
    main()
