# 7. Safety Car & Uncertainty Model Evaluation

| model | n_test_races | test_positive_rate | precision | recall | f1 | roc_auc | pr_auc | brier | ece |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random_forest | 23 | 0.5217 | 0.5217 | 1.0000 | 0.6857 | 0.3712 | 0.4832 | 0.2648 | 0.1743 |
| logistic_regression | 23 | 0.5217 | 0.4762 | 0.8333 | 0.6061 | 0.3636 | 0.4789 | 0.2894 | 0.1818 |
| circuit_bayesian_prior | 23 | 0.5217 | 0.4706 | 0.6667 | 0.5517 | 0.4129 | 0.4921 | 0.3160 | 0.2777 |
| gradient_boosting | 23 | 0.5217 | 0.4706 | 0.6667 | 0.5517 | 0.3788 | 0.5401 | 0.3238 | 0.2444 |

- **Historical Race Sample Size:** 91 races (SC rate=59.3%, VSC rate=45.1%, Red Flag rate=13.2%, Rain rate=16.5%).
