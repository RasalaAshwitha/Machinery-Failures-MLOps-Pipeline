"""Convert between real machine readings and the standardized scale the
model was trained on:   z = (raw - mean) / std

The per-column mean and std live in models/scaler_stats.json, e.g.
    {"num__Temperature_C": {"mean": 62.1, "std": 9.8}, ...}

If that file is missing, load_scaler_stats() tries to rebuild it by itself
from the raw data (a CSV under data/ that has real readings under plain
column names such as Temperature_C) and saves it for next time.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
SCALER_STATS_PATH = ROOT_DIR / "models" / "scaler_stats.json"
DATA_DIR = ROOT_DIR / "data"
NUM_PREFIX = "num__"

# Files that hold the standardized (num__ ...) training data.
STANDARDIZED_CANDIDATES = [
    ROOT_DIR / "data" / "processed" / "train.csv",
    ROOT_DIR / "data" / "interim" / "machinery.csv",
    ROOT_DIR / "data" / "raw" / "machinery_failure_cleaned_dataset.csv",
]


# ------------------------------------------------------------
# Loading / saving
# ------------------------------------------------------------

def _clean_stats(raw_stats):
    if not isinstance(raw_stats, dict):
        return None

    stats = {}
    for feature, values in raw_stats.items():
        try:
            mean = float(values["mean"])
            std = float(values["std"])
        except Exception:
            continue
        if math.isfinite(mean) and math.isfinite(std) and std > 0:
            stats[feature] = {"mean": mean, "std": std}

    return stats or None


def load_scaler_stats(path=None, auto_recover=True):
    """Return {feature: {"mean": float, "std": float}} or None if unavailable."""
    path = Path(path) if path else SCALER_STATS_PATH
    stats = None

    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as file:
                stats = _clean_stats(json.load(file))
        except Exception:
            stats = None

    if stats is None and auto_recover and path == SCALER_STATS_PATH:
        stats = auto_recover_scaler_stats()

    return stats


def save_scaler_stats(stats, path=None):
    path = Path(path) if path else SCALER_STATS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(stats, file, indent=2)
    return path


# ------------------------------------------------------------
# Recovering mean / std from data
# ------------------------------------------------------------

def load_standardized_frame():
    """The standardized training data (columns starting with num__), if found."""
    for path in STANDARDIZED_CANDIDATES:
        if not path.exists():
            continue
        try:
            frame = pd.read_csv(path)
        except Exception:
            continue
        if any(column.startswith(NUM_PREFIX) for column in frame.columns):
            return frame
    return None


def stats_from_frames(raw_df, standardized_df=None):
    """Work out mean/std for every numeric feature.

    If both frames list the same rows in the same order, the exact training
    mean and std come from a straight-line fit (z = raw/std - mean/std).
    Otherwise the mean and std of the raw column are used (a close match).

    Returns (stats, report) where report is a list of (column, method).
    """
    if standardized_df is not None:
        columns = [c for c in standardized_df.columns if c.startswith(NUM_PREFIX)]
    else:
        columns = [NUM_PREFIX + c for c in raw_df.select_dtypes("number").columns]

    same_rows = standardized_df is not None and len(standardized_df) == len(raw_df)

    stats, report = {}, []

    for column in columns:
        plain = column[len(NUM_PREFIX):]

        if plain not in raw_df.columns:
            report.append((column, "missing in raw data"))
            continue

        real = pd.to_numeric(raw_df[plain], errors="coerce")
        mean = float(real.mean())
        std = float(real.std(ddof=0))
        method = "mean/std of raw column"

        if same_rows:
            z = pd.to_numeric(standardized_df[column], errors="coerce")
            ok = real.notna() & z.notna()
            if ok.sum() > 2 and real[ok].std() > 0 and z[ok].std() > 0:
                if np.corrcoef(real[ok], z[ok])[0, 1] > 0.9999:
                    slope, intercept = np.polyfit(real[ok], z[ok], 1)
                    mean, std = float(-intercept / slope), float(1.0 / slope)
                    method = "exact fit"

        if math.isfinite(mean) and math.isfinite(std) and std > 0:
            stats[column] = {"mean": mean, "std": std}
            report.append((column, method))
        else:
            report.append((column, "no usable values"))

    return stats, report


def find_raw_data_file(needed_columns):
    """The CSV under data/ with the most real-reading columns (plain names)."""
    if not DATA_DIR.exists():
        return None

    wanted = {c[len(NUM_PREFIX):] for c in needed_columns}
    best_path, best_hits = None, 0

    for path in DATA_DIR.rglob("*.csv"):
        try:
            header = set(pd.read_csv(path, nrows=0).columns)
        except Exception:
            continue
        hits = len(wanted & header)
        if hits > best_hits:
            best_path, best_hits = path, hits

    return best_path if best_hits >= max(3, len(wanted) // 2) else None


def auto_recover_scaler_stats(save=True):
    """Rebuild the stats from the project's own data. None if it cannot."""
    try:
        standardized = load_standardized_frame()
        if standardized is None:
            return None

        needed = [c for c in standardized.columns if c.startswith(NUM_PREFIX)]
        raw_path = find_raw_data_file(needed)
        if raw_path is None:
            return None

        stats, _ = stats_from_frames(pd.read_csv(raw_path), standardized)
        if not stats:
            return None

        if save:
            try:
                save_scaler_stats(stats)
            except Exception:
                pass

        return stats
    except Exception:
        return None


# ------------------------------------------------------------
# Conversions
# ------------------------------------------------------------

def raw_to_standardized(values, stats):
    """Standardize every feature that has stats; leave the rest (0/1 flags) as is."""
    converted = dict(values)
    for feature, value in values.items():
        if feature in stats:
            mean = stats[feature]["mean"]
            std = stats[feature]["std"]
            converted[feature] = (float(value) - mean) / std
    return converted


def standardized_to_raw(value, feature, stats):
    """Turn one standardized value back into real units."""
    if feature not in stats:
        return float(value)
    return float(value) * stats[feature]["std"] + stats[feature]["mean"]
