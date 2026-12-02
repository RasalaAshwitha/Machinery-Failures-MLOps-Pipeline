"""MLflow tracking for the Streamlit app.

Every prediction is logged as one MLflow run in the experiment
"machinery_failure_app" (inputs as params; score, decision and drift as
metrics). Runs are stored in <project>/mlflow.db (SQLite) unless MLFLOW_TRACKING_URI is
set. Recent MLflow versions no longer accept the old ./mlruns folder store.

View them with (from the project root):
    mlflow ui --backend-store-uri sqlite:///mlflow.db

If mlflow is not installed, every function here quietly does nothing, so the
app keeps working:   pip install mlflow
"""

import importlib.util
import math
import os
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "machinery_failure_app")


def tracking_uri():
    return os.environ.get("MLFLOW_TRACKING_URI") or (
        "sqlite:///" + (ROOT_DIR / "mlflow.db").as_posix()
    )


def ui_command():
    """Command that opens the MLflow UI on the same store (run from the project root)."""
    uri = os.environ.get("MLFLOW_TRACKING_URI") or "sqlite:///mlflow.db"
    return f"mlflow ui --backend-store-uri {uri}"


def mlflow_installed():
    return importlib.util.find_spec("mlflow") is not None


def _setup():
    import mlflow

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)
    return mlflow


def _metric_name(name):
    return re.sub(r"[^0-9A-Za-z_\-\. /]", "_", str(name))[:240]


def log_prediction_run(params, metrics, tags=None):
    """Log one prediction. Returns {"run_id": str|None, "error": str|None}."""
    if not mlflow_installed():
        return {"run_id": None, "error": "mlflow is not installed (pip install mlflow)"}

    try:
        mlflow = _setup()

        clean_metrics = {}
        for key, value in metrics.items():
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                clean_metrics[_metric_name(key)] = number

        run_name = "prediction_" + datetime.now().strftime("%Y%m%d_%H%M%S")

        with mlflow.start_run(run_name=run_name, nested=True) as run:
            mlflow.log_params({_metric_name(k): str(v)[:250] for k, v in params.items()})
            mlflow.log_metrics(clean_metrics)
            mlflow.set_tags({str(k): str(v) for k, v in (tags or {}).items()})
            return {"run_id": run.info.run_id, "error": None}

    except Exception as exc:  # never let tracking break a prediction
        return {"run_id": None, "error": str(exc)[:200]}


def recent_runs(max_results=20):
    """Latest runs as a tidy table, an empty table, or None if unavailable."""
    if not mlflow_installed():
        return None

    try:
        mlflow = _setup()
        runs = mlflow.search_runs(
            experiment_names=[EXPERIMENT_NAME],
            max_results=max_results,
            order_by=["attributes.start_time DESC"],
        )
    except Exception:
        return None

    if runs is None or runs.empty:
        return pd.DataFrame()

    wanted = {
        "start_time": "Time",
        "tags.mlflow.runName": "Run",
        "tags.prediction_label": "Result",
        "metrics.model_score": "Score",
        "metrics.threshold": "Threshold",
        "metrics.drift_share": "Drift share",
    }
    columns = [c for c in wanted if c in runs.columns]
    table = runs[columns].rename(columns=wanted)

    if "Time" in table.columns:
        table["Time"] = pd.to_datetime(table["Time"]).dt.strftime("%Y-%m-%d %H:%M:%S")

    return table
