# Telco Customer Churn Prediction (CM2604 Machine Learning Coursework)

Binary classification of customer churn on the IBM Telco Customer Churn dataset
(7,043 customers, 26.5% churn) using K-Nearest Neighbours, Logistic Regression
and Random Forest, each in three experimental settings:

- **Setting A**: scikit-learn default hyperparameters (baseline)
- **Setting B**: hyperparameters tuned by `GridSearchCV`, 5-fold stratified
  cross-validation, optimising F1
- **Setting C**: Setting B with the decision threshold chosen by
  cross-validation on the training set instead of a fixed 0.5

## Results (held-out test set, 1,409 customers)

| Model | Setting | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| KNN | A: default | 0.560 | 0.521 | 0.540 | 0.773 | 0.508 |
| KNN | B: tuned | 0.631 | 0.559 | 0.593 | 0.842 | 0.645 |
| KNN | C: threshold 0.41 | 0.574 | 0.671 | 0.619 | 0.842 | 0.645 |
| Logistic Regression | A: default | 0.663 | 0.521 | 0.584 | 0.848 | 0.667 |
| Logistic Regression | B: tuned | 0.503 | 0.791 | 0.615 | 0.848 | 0.667 |
| Logistic Regression | C: threshold 0.57 | 0.550 | 0.751 | 0.635 | 0.848 | 0.667 |
| Random Forest | A: default | 0.629 | 0.516 | 0.567 | 0.823 | 0.621 |
| Random Forest | B: tuned | 0.550 | 0.770 | 0.641 | 0.846 | 0.652 |
| Random Forest | C: threshold 0.51 | 0.561 | 0.759 | 0.646 | 0.846 | 0.652 |

Tuned Random Forest has the best F1 (Setting B 95% bootstrap CI 0.602-0.677)
and makes significantly fewer errors than tuned Logistic Regression
(McNemar's test, p < 0.001).

## Project structure

```
data/      WA_Fn-UseC_-Telco-Customer-Churn.csv   (raw dataset)
src/
  data_prep.py        loading, cleaning, feature engineering
  eda.py              Task 1: EDA, statistical tests, outliers, VIF, PCA, K-Means
  train_evaluate.py   Task 2: pipelines, settings A/B/C, evaluation, ablation,
                      bootstrap CIs, McNemar test, fairness audit
outputs/
  figures/            all plots used in the report
  results/            CSV/JSON tables of every number in the report
```

## How to run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cd src
python eda.py              # about 30 seconds
python train_evaluate.py   # about 30 minutes on 2 CPU cores (Random Forest grid)
```

All randomness is fixed with `random_state=42`, so results are reproducible.
Results were produced with Python 3.13 and the exact library versions pinned in `requirements.txt`; newer versions may change results slightly.

## Dataset

IBM Telco Customer Churn, available on Kaggle:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn
