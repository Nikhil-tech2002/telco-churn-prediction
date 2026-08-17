# Telco Customer Churn Prediction & Survival Analysis

End-to-end churn analysis on IBM's Telco Customer Churn dataset (7,043 customers):
who's likely to churn, when they're likely to churn, and why — combining tuned
classification models with Cox survival analysis and SHAP explainability.

## Results

Five model variants, tuned via `RandomizedSearchCV` with 5-fold stratified
cross-validation, evaluated once on a held-out test set:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| XGBoost | 0.746 | 0.514 | 0.799 | 0.625 | 0.848 | 0.658 |
| Random Forest | 0.762 | 0.534 | 0.809 | 0.643 | 0.847 | 0.650 |
| Logistic Regression | 0.805 | 0.658 | 0.552 | 0.601 | 0.846 | 0.632 |
| KNN | 0.801 | 0.641 | 0.570 | 0.603 | 0.838 | 0.612 |
| KNN (PCA-9) | 0.787 | 0.625 | 0.493 | 0.551 | 0.835 | 0.612 |

All five land within 0.013 ROC-AUC of each other — model choice comes down to the
precision/recall trade-off (see notebook Section 8), not raw ranking ability.

**Survival analysis** (Cox Proportional Hazards, concordance = 0.90): a two-year
contract cuts churn hazard by 65% (HR = 0.35); fiber-optic internet raises it by 60%
(HR = 1.60), each holding the other 28 features constant.

**Outlier detection** (Mahalanobis distance, χ² threshold): 3.1% of customers (218 of
7,043) flagged as multivariate outliers.

## What's in this repo

| File | Contents |
|---|---|
| `Telco_Churn_Prediction.ipynb` | The full analysis — EDA, preprocessing, Mahalanobis outlier detection, PCA, 5 tuned classifiers, SHAP, Kaplan-Meier + Cox survival analysis, business insights |
| `data/Telco-Customer-Churn.csv` | The source dataset |
| `HOW_IT_WORKS.md` | How every technique in the notebook actually works — mechanics, a worked example for each, and the real numbers from this run |
| `INTERVIEW_QUESTIONS.md` | 17 threaded Q&A sets covering the project and the ML/stats fundamentals behind it |
| `RESUME_STORY_GUIDE.md` | How to talk through specific resume bullets drawn from this project, and what a recruiter is likely to ask |

## Running it

```bash
pip install -r requirements.txt
jupyter notebook Telco_Churn_Prediction.ipynb
```

## Methodology notes

- **Every hyperparameter is searched, not hand-picked** — `RandomizedSearchCV` (25
  iterations, 5-fold `StratifiedKFold`) for all four base models, plus an independent
  cross-validation stability check afterward.
- **No leakage into the reported metrics** — the feature scaler and PCA transform used
  for modeling are both fit on the training split only; the test set is touched exactly
  once, at final evaluation.
- **PR-AUC is reported alongside ROC-AUC** because the target is imbalanced (26.5%
  churn) — ROC-AUC alone can make models look more similar than they are.
- **Random Forest's recall was 48% with default hyperparameters and 81% once tuned** —
  the untuned number looked like a real limitation of the algorithm; it wasn't.
