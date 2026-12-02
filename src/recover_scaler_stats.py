"""Create models/scaler_stats.json (mean and std per numeric column).

Usage (from the project root):
    python -m src.recover_scaler_stats --raw path/to/file_with_real_values.csv

The raw file needs the real readings under plain column names
(Temperature_C, Vibration_mms, ...). The standardized data (num__ columns)
is found automatically, or pass --standardized <csv>.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.scaling import (  # noqa: E402
    SCALER_STATS_PATH,
    load_standardized_frame,
    save_scaler_stats,
    stats_from_frames,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, help="CSV with real-unit readings")
    parser.add_argument("--standardized", help="CSV with num__ columns")
    args = parser.parse_args()

    raw_df = pd.read_csv(args.raw)
    standardized = (
        pd.read_csv(args.standardized)
        if args.standardized
        else load_standardized_frame()
    )

    stats, report = stats_from_frames(raw_df, standardized)

    for column, method in report:
        if column in stats:
            item = stats[column]
            print(f"ok    {column}: mean={item['mean']:.4f} std={item['std']:.4f} ({method})")
        else:
            print(f"skip  {column}: {method}")

    if not stats:
        print("No columns recovered. Check the column names in your files.")
        sys.exit(1)

    save_scaler_stats(stats)
    print(f"\nSaved {len(stats)} columns to {SCALER_STATS_PATH}")


if __name__ == "__main__":
    main()
