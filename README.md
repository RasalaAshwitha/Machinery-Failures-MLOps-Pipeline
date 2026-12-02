# Machinery Failure Prediction - MLOps pipeline

Predicts `Failure_Within_7_Days` for industrial machinery. Same structure as the
`Finalized_Class_MLops` reference repo, adapted to your machinery data and Sprint 3 work.

## Layout
```
params.yaml                 all settings (trials, CV folds, selection rules, drift thresholds)
dvc.yaml                    5-stage pipeline
requirements.txt
data/raw/machinery_failure_cleaned_dataset.csv     <- put your dataset here
src/data_ingestion.py       load + validate raw data
src/data_preprocessing.py   clean + stratified 80/20 split
src/feature_engineering.py  5 engineered features -> your 24 Sprint 3 features
src/model_building.py       Optuna + CV for 6 models, automatic champion selection
src/model_evaluation.py     one-time evaluation of the champion on the test set
src/monitor_drift.py        KS-test drift monitoring + HTML/JSON/Markdown reports
tests/test_pipeline.py      unit tests
```

## Run
```bash
pip install -r requirements.txt
dvc init                      # once, inside a git repo
dvc repro                     # runs all 5 stages
python -m src.monitor_drift --generate-sample-data              # healthy traffic
python -m src.monitor_drift --simulate-drift --fail-on-drift    # exit code 1 on drift
mlflow ui                     # view experiments
```
Without DVC you can run each stage by hand in the order of `dvc.yaml`
(`python -m src.data_ingestion`, ...).

## Key differences from the reference (and why)
| Reference (Iris) | This project | Reason |
|---|---|---|
| Accuracy | **PR-AUC** (average precision) | only ~6% of rows are failures |
| Accuracy gap rule | **PR-AUC gap** (train - CV) must be < `max_gap_pct` | same overfitting guard |
| KNN/SVM/NB/DT/RF/GB | LogReg/DT/RF/LinearSVM/GaussianNB/GB | your Sprint 3 models |
| Scaler in pipeline | none | features are already standardised |
| `class_weight` unused | `class_weight="balanced"` | rare positive class |
| Macro metrics | precision/recall/F1/ROC-AUC/PR-AUC + confusion matrix | binary problem |

## Things to know
* **Monitoring scale:** numeric features in your cleaned dataset are standardised, so
  production inference logs must be on the same standardised scale as the training data.
* **Thresholds** in `params.yaml` (`max_gap_pct`, `tolerance_pct`, drift threshold) are
  sensible starting points, not tuned values - adjust after your first full run.
* The test set is read only in `model_evaluation.py`. The champion is picked from
  training/CV data alone.
