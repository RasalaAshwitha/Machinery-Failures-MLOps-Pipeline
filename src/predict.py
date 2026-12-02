"""Load the saved champion bundle and predict on processed feature data.

Input CSV must contain the same engineered/processed feature columns used to
train the model (the columns in data/processed/X_train.csv). This script does
not perform raw-data cleaning or feature engineering.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BUNDLE_PATH = Path("models/champion_bundle.joblib")


def load_bundle(bundle_path: str | Path = BUNDLE_PATH) -> dict:
    """Load the model, threshold, and feature metadata."""
    path = Path(bundle_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model bundle not found: {path}. Run `python -m src.model_evaluation` first."
        )

    bundle = joblib.load(path)
    required_keys = {"model", "model_name", "threshold", "feature_names", "score_method"}
    missing = required_keys.difference(bundle)
    if missing:
        raise ValueError(f"Invalid model bundle; missing keys: {sorted(missing)}")
    return bundle


def get_failure_scores(model, X: pd.DataFrame, score_method: str) -> np.ndarray:
    """Return model scores. LinearSVC scores are margins, not probabilities."""
    if score_method == "predict_proba":
        return model.predict_proba(X)[:, 1]
    if score_method == "decision_function":
        return model.decision_function(X)
    raise ValueError(f"Unsupported score method in bundle: {score_method}")


def predict_processed(
    input_csv: str | Path,
    output_csv: str | Path = "reports/new_predictions.csv",
    bundle_path: str | Path = BUNDLE_PATH,
) -> pd.DataFrame:
    """Predict failure labels from a CSV of already-preprocessed features."""
    bundle = load_bundle(bundle_path)
    input_path = Path(input_csv)
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    incoming = pd.read_csv(input_path)
    if incoming.empty:
        raise ValueError("Input CSV contains no rows.")

    feature_names = bundle["feature_names"]
    missing_features = [name for name in feature_names if name not in incoming.columns]
    if missing_features:
        raise ValueError(
            "Input CSV is missing required model features: "
            + ", ".join(missing_features)
        )

    # Match the exact feature order used during training. Extra columns are ignored.
    X = incoming.loc[:, feature_names].copy()
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
        non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
        raise ValueError(f"Model features must be numeric. Non-numeric columns: {non_numeric}")

    if X.isna().any().any():
        null_columns = X.columns[X.isna().any()].tolist()
        raise ValueError(f"Input contains missing values in model features: {null_columns}")

    scores = get_failure_scores(bundle["model"], X, bundle["score_method"])
    threshold = bundle["threshold"]

    if threshold is None:
        predictions = bundle["model"].predict(X).astype(int)
    else:
        predictions = (scores >= float(threshold)).astype(int)

    result = pd.DataFrame({
        "Predicted_Failure_Within_7_Days": predictions,
        "Failure_Score": scores,
    })
    result["Prediction_Label"] = np.where(
        result["Predicted_Failure_Within_7_Days"].eq(1),
        "Failure risk",
        "No failure risk",
    )

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)

    print(f"Loaded model: {bundle['model_name']}")
    print(f"Rows predicted: {len(result)}")
    print(f"Decision threshold: {threshold}")
    if bundle.get("threshold_is_probability") is False:
        print("Note: Failure_Score is a decision-function margin, not a probability.")
    print(f"Predictions saved to: {output_path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict machinery failures using the saved champion model."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="CSV containing already-preprocessed model feature columns.",
    )
    parser.add_argument(
        "--output",
        default="reports/new_predictions.csv",
        help="Path for the prediction output CSV.",
    )
    parser.add_argument(
        "--bundle",
        default=str(BUNDLE_PATH),
        help="Path to the saved champion model bundle.",
    )
    args = parser.parse_args()
    predict_processed(args.input, args.output, args.bundle)


if __name__ == "__main__":
    main()
