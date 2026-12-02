"""Model building with automated multi-criteria champion selection.

Step 1  Train all six models (Optuna search + stratified CV per model).
Step 2  Measure six criteria per model:
        model size (MB), training time (s), prediction time (ms),
        training PR-AUC (%), validation PR-AUC (%), PR-AUC gap (pp).
Step 3  Apply selection rules:
        - PR-AUC gap must be strictly below the configured threshold
        - higher validation PR-AUC preferred
        - smaller size / lower training time / lower prediction time preferred
Step 4  Select the champion automatically and write reports/model_selection.json.

PR-AUC (average precision) is used instead of accuracy because only ~6% of the
rows are failures: a model that never predicts a failure would still score ~94%
accuracy. The test set is NEVER read here; final evaluation happens in
model_evaluation.py.
"""

from pathlib import Path

import json
import os
import shutil
import time
import warnings

# Set before importing scikit-learn/joblib components.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

PARAMS_PATH = Path(os.getenv("PARAMS_PATH", "params.yaml"))
X_TRAIN_PATH = Path("data/processed/X_train.csv")
Y_TRAIN_PATH = Path("data/processed/y_train.csv")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
SELECTION_PATH = REPORTS_DIR / "model_selection.json"
COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison.csv"
COMPARISON_MD_PATH = REPORTS_DIR / "model_comparison.md"

TARGET = "Failure_Within_7_Days"

MODEL_NAMES = [
    "Logistic_Regression",
    "Decision_Tree",
    "Random_Forest",
    "Linear_SVM",
    "Gaussian_Naive_Bayes",
    "Gradient_Boosting",
]

DISPLAY_NAMES = {
    "Logistic_Regression": "Logistic Regression",
    "Decision_Tree": "Decision Tree",
    "Random_Forest": "Random Forest",
    "Linear_SVM": "Linear SVM",
    "Gaussian_Naive_Bayes": "Gaussian NB",
    "Gradient_Boosting": "Gradient Boosting",
}


# --------------------------------------------------------------------------
# Search space / estimator construction
# --------------------------------------------------------------------------
def suggest_params(model_name, trial):
    if model_name == "Logistic_Regression":
        return {
            "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
            "solver": trial.suggest_categorical("solver", ["lbfgs", "liblinear"]),
        }
    if model_name == "Decision_Tree":
        return {
            "criterion": trial.suggest_categorical("criterion", ["gini", "entropy", "log_loss"]),
            "max_depth": trial.suggest_int("max_depth", 2, 24),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 15),
            "max_features": trial.suggest_categorical("max_features", [None, "sqrt", "log2"]),
        }
    if model_name == "Random_Forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 6, 28),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 15),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        }
    if model_name == "Linear_SVM":
        return {
            "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
            "loss": trial.suggest_categorical("loss", ["hinge", "squared_hinge"]),
        }
    if model_name == "Gaussian_Naive_Bayes":
        return {"var_smoothing": trial.suggest_float("var_smoothing", 1e-12, 1e-7, log=True)}
    if model_name == "Gradient_Boosting":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 300, step=20),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.25, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 15),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 9),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "max_features": trial.suggest_categorical("max_features", [None, "sqrt", "log2"]),
        }
    raise ValueError(f"Unknown model: {model_name}")


def build_estimator(model_name, params, random_state=42):
    # class_weight="balanced" because failures are rare. The features are already
    # standardised in the cleaned dataset, so no scaler is needed here.
    if model_name == "Logistic_Regression":
        return LogisticRegression(
            **params, max_iter=2000, class_weight="balanced", random_state=random_state
        )
    if model_name == "Decision_Tree":
        return DecisionTreeClassifier(
            **params, class_weight="balanced", random_state=random_state
        )
    if model_name == "Random_Forest":
        # n_jobs=1: CV folds are parallelised instead, and single-row latency
        # is not inflated by joblib overhead.
        return RandomForestClassifier(
            **params, class_weight="balanced", random_state=random_state, n_jobs=1
        )
    if model_name == "Linear_SVM":
        return LinearSVC(
            **params, class_weight="balanced", random_state=random_state, max_iter=10000
        )
    if model_name == "Gaussian_Naive_Bayes":
        return GaussianNB(**params)
    if model_name == "Gradient_Boosting":
        return GradientBoostingClassifier(**params, random_state=random_state)
    raise ValueError(f"Unknown model: {model_name}")


def positive_class_score(model, X):
    """Probability of failure if available, otherwise the SVM decision score."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def pr_auc(model, X, y):
    return float(average_precision_score(y, positive_class_score(model, X)))


# --------------------------------------------------------------------------
# Step 2: criteria measurement helpers
# --------------------------------------------------------------------------
def fit_with_timing(model_name, params, X, y, repeats, random_state=42):
    """Fit the final estimator `repeats` times; return the last fitted model and
    the median wall-clock fit time in seconds."""
    times = []
    model = None
    for _ in range(max(1, repeats)):
        model = build_estimator(model_name, params, random_state=random_state)
        start = time.perf_counter()
        model.fit(X, y)
        times.append(time.perf_counter() - start)
    return model, float(np.median(times))


def measure_prediction_ms(model, X, n_samples, repeats, seed):
    """Median latency (ms) of ONE single-row prediction.

    Uses rows from the TRAINING data only; the test set is never touched.
    """
    sample = X.sample(n=min(n_samples, len(X)), random_state=seed)
    rows = [sample.iloc[[i]] for i in range(len(sample))]
    for row in rows[:3]:  # warm-up
        model.predict(row)

    per_repeat_ms = []
    for _ in range(max(1, repeats)):
        start = time.perf_counter()
        for row in rows:
            model.predict(row)
        per_repeat_ms.append((time.perf_counter() - start) / len(rows) * 1000.0)
    return float(np.median(per_repeat_ms))


def file_size_mb(path):
    return os.path.getsize(path) / (1024 * 1024)


# --------------------------------------------------------------------------
# Step 3 + 4: selection logic
# --------------------------------------------------------------------------
def _normalise(values):
    lo, hi = min(values.values()), max(values.values())
    if hi - lo < 1e-12:
        return {k: 0.0 for k in values}
    return {k: (v - lo) / (hi - lo) for k, v in values.items()}


def select_champion(results, cfg):
    """Apply the selection rules. Mutates `results` with eligibility/status
    fields and returns (champion, explanation, fallback_used, ranked)."""
    gap_limit = float(cfg["max_gap_pct"])
    tolerance = float(cfg["tolerance_pct"])
    weights = cfg["weights"]

    # Rule 1: gap must be STRICTLY below the limit.
    for r in results.values():
        r["eligible"] = bool(r["pr_auc_gap_pct"] < gap_limit)

    eligible = {n: r for n, r in results.items() if r["eligible"]}
    fallback_used = False
    if not eligible:
        if cfg.get("fallback_if_none_eligible", "smallest_gap") == "error":
            raise RuntimeError(f"No model has a PR-AUC gap strictly below {gap_limit} pp.")
        warnings.warn("No eligible model; falling back to smallest PR-AUC gap.")
        fallback_used = True
        eligible = dict(results)

    # Rule 2: validation PR-AUC first. Models within `tolerance` pp of the best
    # are finalists (in fallback mode: the smallest-gap model(s)).
    best_val = max(r["validation_pr_auc_pct"] for r in eligible.values())
    if fallback_used:
        smallest_gap = min(r["pr_auc_gap_pct"] for r in eligible.values())
        finalists = {
            n: r for n, r in eligible.items()
            if r["pr_auc_gap_pct"] - smallest_gap < 1e-9
        }
    else:
        finalists = {
            n: r for n, r in eligible.items()
            if best_val - r["validation_pr_auc_pct"] <= tolerance + 1e-9
        }

    # Rules 3-5: smaller size, lower training time, lower prediction time.
    norm_size = _normalise({n: r["model_size_mb"] for n, r in finalists.items()})
    norm_train = _normalise({n: r["training_time_seconds"] for n, r in finalists.items()})
    norm_pred = _normalise({n: r["prediction_time_ms"] for n, r in finalists.items()})
    for n, r in finalists.items():
        r["selection_cost"] = float(
            weights["model_size_mb"] * norm_size[n]
            + weights["training_time_seconds"] * norm_train[n]
            + weights["prediction_time_ms"] * norm_pred[n]
        )

    # Lowest cost wins; ties -> higher validation PR-AUC -> name (deterministic).
    ranked = sorted(
        finalists,
        key=lambda n: (
            round(finalists[n]["selection_cost"], 12),
            -finalists[n]["validation_pr_auc_pct"],
            n,
        ),
    )
    champion = ranked[0]

    for n, r in results.items():
        if n == champion:
            r["status"] = "champion"
        elif n in finalists:
            r["status"] = "finalist_runner_up"
        elif r["eligible"]:
            r["status"] = "eligible_but_below_pr_auc_tolerance"
        else:
            r["status"] = f"rejected_pr_auc_gap_>={gap_limit}pp"
    for rank, n in enumerate(ranked, start=1):
        results[n]["finalist_rank"] = rank

    basis = (
        "no model met the gap rule, so the smallest gap was used"
        if fallback_used else f"passed gap rule (< {gap_limit} pp)"
    )
    explanation = (
        f"{DISPLAY_NAMES.get(champion, champion)} selected: {basis}; "
        f"{len(finalists)} finalist(s) within {tolerance} pp of best validation "
        f"PR-AUC ({best_val:.2f}%); lowest weighted size/train-time/predict-time cost."
    )
    return champion, explanation, fallback_used, ranked


def write_comparison_reports(results, champion):
    rows = []
    for name in MODEL_NAMES:
        r = results[name]
        rows.append({
            "Model": DISPLAY_NAMES[name],
            "Size MB": round(r["model_size_mb"], 4),
            "Train time s": round(r["training_time_seconds"], 4),
            "Predict ms": round(r["prediction_time_ms"], 4),
            "Train PR-AUC %": round(r["training_pr_auc_pct"], 2),
            "Val PR-AUC %": round(r["validation_pr_auc_pct"], 2),
            "Gap pp": round(r["pr_auc_gap_pct"], 2),
            "Eligible": "Yes" if r["eligible"] else "No",
            "Status": r["status"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(COMPARISON_CSV_PATH, index=False)

    header = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.values]
    md = "\n".join(
        ["# Model Comparison", "", header, sep, *body, "",
         f"**Champion:** {DISPLAY_NAMES[champion]}", ""]
    )
    COMPARISON_MD_PATH.write_text(md, encoding="utf-8")
    return df


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    with open(PARAMS_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    sel_cfg = config["selection"]
    meas_cfg = config["measurement"]
    gap_limit = float(sel_cfg["max_gap_pct"])
    use_penalty = bool(sel_cfg.get("gap_penalty_in_search", True))
    penalty_weight = float(sel_cfg.get("gap_penalty_weight", 1.0))

    X_train = pd.read_csv(X_TRAIN_PATH)
    y_train = pd.read_csv(Y_TRAIN_PATH)[TARGET].astype(int)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    random_state = int(config["random_state"])
    cv_folds = int(config["cv_folds"])
    n_trials = int(config["n_trials"])
    cv_n_jobs = int(config.get("cv_n_jobs", -1))

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", None)
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config["experiment_name"])

    results = {}

    # ---------------- Step 1 + 2: train all six models, measure criteria ----
    for model_name in MODEL_NAMES:
        print(f"\n--- Optimizing {model_name} ---")
        with mlflow.start_run(run_name=model_name):
            mlflow.log_param("model_name", model_name)
            mlflow.log_param("n_trials", n_trials)
            mlflow.log_param("cv_folds", cv_folds)
            mlflow.log_param("random_state", random_state)
            mlflow.log_param("max_gap_pct", gap_limit)
            mlflow.log_param("optimization_metric", "average_precision")

            def objective(trial):
                model_params = suggest_params(model_name, trial)
                candidate = build_estimator(model_name, model_params, random_state=random_state)
                cv = StratifiedKFold(
                    n_splits=cv_folds, shuffle=True, random_state=random_state
                )
                cv_result = cross_validate(
                    candidate, X_train, y_train, scoring="average_precision", cv=cv,
                    n_jobs=cv_n_jobs, return_train_score=True,
                )
                val_score = float(cv_result["test_score"].mean())
                train_score = float(cv_result["train_score"].mean())
                gap_pct = (train_score - val_score) * 100.0

                # Steer the search away from overfit configurations.
                objective_value = val_score
                if use_penalty and gap_pct >= gap_limit:
                    objective_value -= penalty_weight * (gap_pct - gap_limit + 1.0) / 100.0

                trial.set_user_attr("cv_validation_pr_auc", val_score)
                trial.set_user_attr("cv_training_pr_auc", train_score)
                trial.set_user_attr("cv_gap_pct", gap_pct)

                with mlflow.start_run(
                    run_name=f"{model_name}_trial_{trial.number}", nested=True
                ):
                    mlflow.log_params(model_params)
                    mlflow.log_metric("cv_pr_auc", val_score)
                    mlflow.log_metric("cv_train_pr_auc", train_score)
                    mlflow.log_metric("cv_gap_pct", gap_pct)
                    mlflow.log_metric("objective_value", float(objective_value))
                return float(objective_value)

            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=random_state),
            )
            search_start = time.time()
            study.optimize(objective, n_trials=n_trials)
            search_time = time.time() - search_start

            best_model_params = dict(study.best_params)
            best_cv_val = float(study.best_trial.user_attrs["cv_validation_pr_auc"])

            # Final model on the full training set, timed.
            final_model, train_time = fit_with_timing(
                model_name, best_model_params, X_train, y_train,
                int(meas_cfg["training_time_repeats"]), random_state=random_state,
            )
            model_path = MODELS_DIR / f"{model_name}.pkl"
            joblib.dump(final_model, model_path)
            size_mb = file_size_mb(model_path)

            # Training PR-AUC: final model on the data it was fitted on.
            train_pr_pct = 100.0 * pr_auc(final_model, X_train, y_train)
            # Validation PR-AUC: stratified-CV PR-AUC of the best config.
            val_pr_pct = 100.0 * best_cv_val
            gap_pct = train_pr_pct - val_pr_pct

            pred_ms = measure_prediction_ms(
                final_model, X_train,
                int(meas_cfg["prediction_n_samples"]),
                int(meas_cfg["prediction_repeats"]),
                random_state,
            )

            mlflow.log_params({f"best_{k}": v for k, v in best_model_params.items()})
            mlflow.log_metrics({
                "best_cv_pr_auc": best_cv_val,
                "training_pr_auc_pct": train_pr_pct,
                "validation_pr_auc_pct": val_pr_pct,
                "pr_auc_gap_pct": gap_pct,
                "model_size_mb": size_mb,
                "training_time_seconds": train_time,
                "prediction_time_ms": pred_ms,
                "search_time_seconds": float(search_time),
            })
            mlflow.log_artifact(str(model_path), artifact_path="models")
            mlflow.sklearn.log_model(
            final_model,
            name=f"{model_name}_machinery_model",
            serialization_format="cloudpickle",  # skops rejects tree models
)

            results[model_name] = {
                "best_params": best_model_params,
                "model_size_mb": float(size_mb),
                "training_time_seconds": float(train_time),
                "prediction_time_ms": float(pred_ms),
                "training_pr_auc_pct": float(train_pr_pct),
                "validation_pr_auc_pct": float(val_pr_pct),
                "pr_auc_gap_pct": float(gap_pct),
                "search_time_seconds": float(search_time),
                "model_path": str(model_path).replace("\\", "/"),
            }
            print(
                f"{model_name}: val PR-AUC={val_pr_pct:.2f}% train={train_pr_pct:.2f}% "
                f"gap={gap_pct:.2f}pp size={size_mb:.3f}MB "
                f"fit={train_time:.3f}s predict={pred_ms:.3f}ms"
            )

    # ---------------- Step 3 + 4: rules and automatic champion ------------
    champion, explanation, fallback_used, ranked = select_champion(results, sel_cfg)

    champion_path = MODELS_DIR / "model.pkl"
    shutil.copy2(MODELS_DIR / f"{champion}.pkl", champion_path)
    champ = results[champion]

    selection = dict(results)  # per-model entries stay at top level
    selection["champion"] = {
        # Keys read by model_evaluation.py:
        "model_name": champion,
        "best_cv_pr_auc": champ["validation_pr_auc_pct"] / 100.0,
        "display_name": DISPLAY_NAMES[champion],
        "criteria": {
            "model_size_mb": champ["model_size_mb"],
            "training_time_seconds": champ["training_time_seconds"],
            "prediction_time_ms": champ["prediction_time_ms"],
            "training_pr_auc_pct": champ["training_pr_auc_pct"],
            "validation_pr_auc_pct": champ["validation_pr_auc_pct"],
            "pr_auc_gap_pct": champ["pr_auc_gap_pct"],
        },
        "explanation": explanation,
    }
    selection["champion_model_path"] = str(champion_path).replace("\\", "/")
    selection["selection_policy"] = {
        "max_pr_auc_gap_pct (strictly below)": gap_limit,
        "tolerance_pct": float(sel_cfg["tolerance_pct"]),
        "weights": sel_cfg["weights"],
        "fallback_used": fallback_used,
        "finalist_ranking": ranked,
        "selection_data": "training data only (CV validation); test set untouched",
    }

    with open(SELECTION_PATH, "w", encoding="utf-8") as file:
        json.dump(selection, file, indent=4)
    comparison = write_comparison_reports(results, champion)

    with mlflow.start_run(run_name="champion_selection"):
        mlflow.log_param("champion_model", champion)
        mlflow.log_param("fallback_used", fallback_used)
        mlflow.log_metrics({
            "champion_validation_pr_auc_pct": champ["validation_pr_auc_pct"],
            "champion_pr_auc_gap_pct": champ["pr_auc_gap_pct"],
            "champion_model_size_mb": champ["model_size_mb"],
            "champion_training_time_seconds": champ["training_time_seconds"],
            "champion_prediction_time_ms": champ["prediction_time_ms"],
        })
        mlflow.log_artifact(str(SELECTION_PATH))
        mlflow.log_artifact(str(COMPARISON_CSV_PATH))
        mlflow.log_artifact(str(COMPARISON_MD_PATH))

    print("\n=== Model comparison ===")
    print(comparison.drop(columns=["Status"]).to_string(index=False))
    print(f"\nChampion: {DISPLAY_NAMES[champion]}")
    print(explanation)
    print(f"Champion model saved to: {champion_path}")
    print(f"Selection details: {SELECTION_PATH}")
    print(f"Comparison report: {COMPARISON_CSV_PATH} / {COMPARISON_MD_PATH}")


if __name__ == "__main__":
    main()
