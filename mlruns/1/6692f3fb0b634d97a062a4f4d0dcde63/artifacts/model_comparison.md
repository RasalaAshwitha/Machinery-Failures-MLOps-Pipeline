# Model Comparison

| Model | Size MB | Train time s | Predict ms | Train PR-AUC % | Val PR-AUC % | Gap pp | Eligible | Status |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.0019 | 0.11 | 0.4841 | 75.39 | 75.23 | 0.16 | Yes | finalist_runner_up |
| Decision Tree | 0.0043 | 0.0831 | 0.5261 | 42.21 | 40.13 | 2.08 | Yes | eligible_but_below_pr_auc_tolerance |
| Random Forest | 3.6695 | 37.1378 | 4.7703 | 86.02 | 73.48 | 12.54 | No | rejected_pr_auc_gap_>=10.0pp |
| Linear SVM | 0.0017 | 0.0946 | 0.4703 | 75.38 | 75.22 | 0.16 | Yes | champion |
| Gaussian NB | 0.0023 | 0.0265 | 0.5201 | 64.42 | 63.74 | 0.68 | Yes | eligible_but_below_pr_auc_tolerance |
| Gradient Boosting | 0.8812 | 14.5583 | 2.8714 | 79.88 | 73.64 | 6.25 | Yes | eligible_but_below_pr_auc_tolerance |

**Champion:** Linear SVM
