"""Tune the champion decision threshold on OOF training scores, then evaluate once on test.

The champion model is selected in model_building.py. This script does not change
that model choice. Threshold selection uses training-only out-of-fold scores;
the untouched test set is used only for final evaluation.
"""

from pathlib import Path

import json
import os

import joblib
import mlflow
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_recall_curve

from src.model_building import build_estimator, positive_class_score
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PARAMS_PATH = Path(os.getenv("PARAMS_PATH", "params.yaml"))
X_TRAIN_PATH = Path("data/processed/X_train.csv")
Y_TRAIN_PATH = Path("data/processed/y_train.csv")
X_TEST_PATH = Path("data/processed/X_test.csv")
Y_TEST_PATH = Path("data/processed/y_test.csv")
SELECTION_PATH = Path("reports/model_selection.json")
COMPARISON_CSV_PATH = Path("reports/model_comparison.csv")
METRICS_PATH = Path("reports/metrics.json")
DETAILS_PATH = Path("reports/evaluation_details.json")
PREDICTIONS_PATH = Path("reports/test_predictions.csv")
REPORT_PATH = Path("reports/final_classification_report.txt")
THRESHOLD_REPORT_PATH = Path("reports/threshold_tuning.csv")
THRESHOLD_PLOT_PATH = Path("reports/threshold_precision_recall.png")
MODEL_BUNDLE_PATH = Path("models/champion_bundle.joblib")

TARGET = "Failure_Within_7_Days"

MODEL_NAMES = [
    "Logistic_Regression",
    "Decision_Tree",
    "Random_Forest",
    "Linear_SVM",
    "Gaussian_Naive_Bayes",
    "Gradient_Boosting",
]


def positive_class_score(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def evaluate_model(model, X_test, y_test, threshold=None):
    """Evaluate ranking metrics from scores and classification metrics at threshold."""
    scores = positive_class_score(model, X_test)
    predictions = model.predict(X_test) if threshold is None else (scores >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "pr_auc": float(average_precision_score(y_test, scores)),
    }


def generate_oof_scores(model_name, best_params, X_train, y_train, cv_folds, random_state):
    """Generate out-of-fold scores using training data only."""
    splitter = StratifiedKFold(
        n_splits=int(cv_folds), shuffle=True, random_state=int(random_state)
    )
    oof_scores = np.full(len(X_train), np.nan, dtype=float)

    for fold_number, (fit_idx, valid_idx) in enumerate(splitter.split(X_train, y_train), start=1):
        fold_model = build_estimator(model_name, best_params, random_state=int(random_state))
        X_fit = X_train.iloc[fit_idx]
        X_valid = X_train.iloc[valid_idx]
        y_fit = y_train.iloc[fit_idx]
        fold_model.fit(X_fit, y_fit)
        oof_scores[valid_idx] = positive_class_score(fold_model, X_valid)
        print(f"Threshold tuning: completed fold {fold_number}/{cv_folds}")

    if not np.isfinite(oof_scores).all():
        raise RuntimeError("OOF scoring failed: some training rows have no valid score.")
    return oof_scores


def choose_threshold(y_true, scores, target_recall):
    """Choose the highest-precision threshold that meets the minimum recall target."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        raise RuntimeError("Unable to tune threshold: no threshold candidates were generated.")

    candidate_precision = precision[:-1]
    candidate_recall = recall[:-1]
    feasible = np.flatnonzero(candidate_recall >= float(target_recall))

    if len(feasible) == 0:
        raise RuntimeError(
            f"No threshold achieved the configured minimum recall of {target_recall:.3f}."
        )

    # Maximise precision; ties prefer higher recall, then the higher threshold.
    best_idx = max(
        feasible,
        key=lambda i: (
            float(candidate_precision[i]),
            float(candidate_recall[i]),
            float(thresholds[i]),
        ),
    )
    threshold = float(thresholds[best_idx])
    oof_predictions = (scores >= threshold).astype(int)

    tuning_report = pd.DataFrame({
        "threshold": thresholds,
        "precision": candidate_precision,
        "recall": candidate_recall,
        "f1": [
            float(f1_score(y_true, (scores >= t).astype(int), zero_division=0))
            for t in thresholds
        ],
        "meets_target_recall": candidate_recall >= float(target_recall),
    })
    selected = {
        "threshold": threshold,
        "target_recall": float(target_recall),
        "oof_precision": float(precision_score(y_true, oof_predictions, zero_division=0)),
        "oof_recall": float(recall_score(y_true, oof_predictions, zero_division=0)),
        "oof_f1": float(f1_score(y_true, oof_predictions, zero_division=0)),
        "oof_pr_auc": float(average_precision_score(y_true, scores)),
        "threshold_method": "out_of_fold_training_scores_max_precision_at_minimum_recall",
    }
    return selected, tuning_report


def save_threshold_plot(y_true, scores, threshold, target_recall, output_path):
    """Save a precision-recall curve with the selected operating point."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    selected_predictions = (scores >= threshold).astype(int)
    selected_precision = precision_score(y_true, selected_predictions, zero_division=0)
    selected_recall = recall_score(y_true, selected_predictions, zero_division=0)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label="Out-of-fold precision-recall curve")
    plt.axvline(
        x=target_recall, linestyle="--",
        label=f"Minimum target recall ({target_recall:.0%})"
    )
    plt.scatter(
        [selected_recall], [selected_precision], marker="o", s=70,
        label=f"Selected threshold = {threshold:.4f}"
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Threshold Selection – Training OOF Predictions")
    plt.xlim(0, 1.01)
    plt.ylim(0, 1.01)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def main():
    with open(PARAMS_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    X_train = pd.read_csv(X_TRAIN_PATH)
    y_train = pd.read_csv(Y_TRAIN_PATH)[TARGET].astype(int)
    X_test = pd.read_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH)[TARGET].astype(int)

    with open(SELECTION_PATH, "r", encoding="utf-8") as file:
        selection = json.load(file)

    champion_info = selection["champion"]
    champion_name = champion_info["model_name"]
    champion = joblib.load(Path(selection["champion_model_path"]))
    criteria = champion_info["criteria"]
    policy = selection["selection_policy"]

    # Select the operating threshold using out-of-fold TRAINING scores only.
    threshold_cfg = config.get("threshold_tuning", {})
    if threshold_cfg.get("enabled", True):
        target_recall = float(threshold_cfg.get("target_recall", 0.95))
        oof_scores = generate_oof_scores(
            champion_name,
            selection[champion_name]["best_params"],
            X_train,
            y_train,
            int(threshold_cfg.get("cv_folds", config["cv_folds"])),
            int(config["random_state"]),
        )
        threshold_info, threshold_report = choose_threshold(
            y_train.to_numpy(), oof_scores, target_recall
        )
        threshold = threshold_info["threshold"]
        THRESHOLD_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        threshold_report.to_csv(THRESHOLD_REPORT_PATH, index=False)
        save_threshold_plot(
            y_train.to_numpy(), oof_scores, threshold, target_recall, THRESHOLD_PLOT_PATH
        )
        selection["threshold_tuning"] = threshold_info
        with open(SELECTION_PATH, "w", encoding="utf-8") as file:
            json.dump(selection, file, indent=4)
        print(
            f"Selected threshold={threshold:.6f} using OOF training scores; "
            f"OOF precision={threshold_info['oof_precision']:.4f}, "
            f"recall={threshold_info['oof_recall']:.4f}"
        )
    else:
        threshold = None
        threshold_info = {
            "threshold": None,
            "method": "disabled; estimator default predict() threshold used",
        }

    # Persist the champion and its operating threshold together. The bundle
    # expects the same engineered/processed feature columns used during training.
    MODEL_BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    score_method = (
        "predict_proba"
        if hasattr(champion, "predict_proba")
        else "decision_function"
    )
    model_bundle = {
        "model": champion,
        "model_name": champion_name,
        "threshold": float(threshold) if threshold is not None else None,
        "threshold_method": threshold_info.get(
            "threshold_method",
            "estimator_default_predict",
        ),
        "score_method": score_method,
        "feature_names": list(X_train.columns),
        "target_name": TARGET,
        "threshold_is_probability": score_method == "predict_proba",
    }
    joblib.dump(model_bundle, MODEL_BUNDLE_PATH)
    print(f"Champion model bundle saved to: {MODEL_BUNDLE_PATH}")

    # Test metrics for ALL candidates are for comparison/reporting only.
    # The selected champion uses the tuned threshold; other models use predict().
    all_results = {}
    for model_name in MODEL_NAMES:
        model = joblib.load(Path("models") / f"{model_name}.pkl")
        model_threshold = threshold if model_name == champion_name else None
        all_results[model_name] = evaluate_model(
            model, X_test, y_test, threshold=model_threshold
        )

    champion_metrics = evaluate_model(champion, X_test, y_test, threshold=threshold)
    y_score = positive_class_score(champion, X_test)
    y_pred = champion.predict(X_test) if threshold is None else (y_score >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    report_text = classification_report(y_test, y_pred, zero_division=0)
    report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    test_pr_pct = champion_metrics["pr_auc"] * 100.0

    # Flat, numeric-only file so `dvc metrics show` stays readable.
    metrics = {
        **champion_metrics,
        "true_negatives": int(cm[0, 0]),
        "false_positives": int(cm[0, 1]),
        "false_negatives": int(cm[1, 0]),
        "true_positives": int(cm[1, 1]),
        "champion_cv_pr_auc": champion_info["best_cv_pr_auc"],
        "champion_training_pr_auc_pct": criteria["training_pr_auc_pct"],
        "champion_validation_pr_auc_pct": criteria["validation_pr_auc_pct"],
        "champion_pr_auc_gap_pct": criteria["pr_auc_gap_pct"],
        "champion_model_size_mb": criteria["model_size_mb"],
        "champion_training_time_seconds": criteria["training_time_seconds"],
        "champion_prediction_time_ms": criteria["prediction_time_ms"],
        "test_vs_validation_gap_pct": criteria["validation_pr_auc_pct"] - test_pr_pct,
        "decision_threshold": float(threshold) if threshold is not None else None,
        "threshold_target_recall": threshold_info.get("target_recall"),
        "threshold_oof_precision": threshold_info.get("oof_precision"),
        "threshold_oof_recall": threshold_info.get("oof_recall"),
        "threshold_oof_f1": threshold_info.get("oof_f1"),
    }

    details = {
        "champion_model": champion_name,
        "threshold_tuning": threshold_info,
        "selection_basis": (
            "automated multi-criteria selection: PR-AUC gap strictly below "
            f"{policy['max_pr_auc_gap_pct (strictly below)']} pp, then highest validation "
            "PR-AUC (within tolerance), then smaller model size, lower training "
            "time and lower prediction time"
        ),
        "selection_explanation": champion_info["explanation"],
        "selection_policy": policy,
        "selection_comparison": {
            name: {
                k: selection[name][k]
                for k in (
                    "model_size_mb",
                    "training_time_seconds",
                    "prediction_time_ms",
                    "training_pr_auc_pct",
                    "validation_pr_auc_pct",
                    "pr_auc_gap_pct",
                    "eligible",
                    "status",
                )
            }
            for name in MODEL_NAMES
        },
        "all_models_test_metrics": all_results,
        "confusion_matrix": cm.tolist(),
        "champion_classification_report": report_dict,
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)
    with open(DETAILS_PATH, "w", encoding="utf-8") as file:
        json.dump(details, file, indent=4)
    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write(f"Final model: {champion_name}\n")
        file.write(f"Best parameters: {json.dumps(selection[champion_name]['best_params'], indent=4)}\n\n")
        file.write(f"Decision threshold: {threshold}\n")
        file.write(f"Threshold tuning (OOF training): {json.dumps(threshold_info, indent=4)}\n\n")
        file.write(f"Metrics: {json.dumps(champion_metrics, indent=4)}\n\n")
        file.write(f"Confusion matrix:\n{cm}\n\n{report_text}")

    pd.DataFrame({
        "Actual_Failure_Within_7_Days": y_test.to_numpy(),
        "Predicted_Failure_Within_7_Days": y_pred,
        "Failure_Score": y_score,
    }).to_csv(PREDICTIONS_PATH, index=False)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", None)
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config["experiment_name"])

    with mlflow.start_run(run_name="champion_evaluation"):
        mlflow.log_param("champion_model", champion_name)
        mlflow.log_param("selection_method", "multi_criteria_pr_auc_gap_size_time")
        if threshold is not None:
            mlflow.log_param("decision_threshold", threshold)
            mlflow.log_param("threshold_target_recall", threshold_info["target_recall"])
        mlflow.log_metrics({f"test_{k}": v for k, v in champion_metrics.items()})
        mlflow.log_metrics({
            "champion_training_pr_auc_pct": criteria["training_pr_auc_pct"],
            "champion_validation_pr_auc_pct": criteria["validation_pr_auc_pct"],
            "champion_pr_auc_gap_pct": criteria["pr_auc_gap_pct"],
            "champion_model_size_mb": criteria["model_size_mb"],
            "champion_training_time_seconds": criteria["training_time_seconds"],
            "champion_prediction_time_ms": criteria["prediction_time_ms"],
        })
        artifact_paths = [METRICS_PATH, DETAILS_PATH, SELECTION_PATH, REPORT_PATH, PREDICTIONS_PATH, MODEL_BUNDLE_PATH]
        if THRESHOLD_REPORT_PATH.exists():
            artifact_paths.append(THRESHOLD_REPORT_PATH)
        if THRESHOLD_PLOT_PATH.exists():
            artifact_paths.append(THRESHOLD_PLOT_PATH)
        for path in artifact_paths:
            mlflow.log_artifact(str(path))
        if COMPARISON_CSV_PATH.exists():
            mlflow.log_artifact(str(COMPARISON_CSV_PATH))

    print(f"Champion model: {champion_name}")
    print(f"Why: {champion_info['explanation']}")
    print(f"Validation PR-AUC: {criteria['validation_pr_auc_pct']:.2f}% "
          f"Gap: {criteria['pr_auc_gap_pct']:.2f}pp")
    print("\n===== FINAL TEST METRICS =====")
    for name, value in champion_metrics.items():
        print(f"{name}: {value:.4f}")
    print(f"\nConfusion matrix:\n{cm}")
    print(f"\n{report_text}")
    if threshold is not None:
        print(f"Decision threshold: {threshold:.6f} (selected on OOF training data)")
        print(f"Threshold tuning report: {THRESHOLD_REPORT_PATH}")
        print(f"Threshold precision-recall plot: {THRESHOLD_PLOT_PATH}")
    print(f"Metrics saved to: {METRICS_PATH}")
    print(f"Prediction-ready bundle saved to: {MODEL_BUNDLE_PATH}")


if __name__ == "__main__":
    main()
