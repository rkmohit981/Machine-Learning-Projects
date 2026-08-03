# Credit Card Fraud Detection

A machine learning project to detect fraudulent credit card transactions using a highly imbalanced real-world dataset. This project focuses not just on model accuracy, but on correctly handling severe class imbalance, evaluating with the right metrics, and debugging real data pipeline issues.

## Problem Statement

Given anonymized credit card transaction data, predict whether a transaction is fraudulent (`Class = 1`) or normal (`Class = 0`). The core challenge: fraud makes up only **0.17%** of all transactions, so naive accuracy-based approaches fail completely.

## Dataset

- **Source:** [Credit Card Fraud Detection — Kaggle (ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions, 31 columns
- **Features:** `Time`, `V1`–`V28` (PCA-transformed, anonymized), `Amount`, `Class` (target)
- **Class distribution:** 284,315 normal vs. 492 fraud transactions

The dataset is not included in this repo due to size — see [Setup](#setup) below to download it.

## Exploratory Data Analysis — Key Findings

- No missing values; duplicate rows were identified and removed.
- No multicollinearity among `V1`–`V28` — expected, since PCA components are mathematically orthogonal.
- Individual feature correlations with `Class` were weak (highest: `V11` at 0.15, `V17` at -0.31) — no single feature is strongly predictive alone, which pointed toward tree-based ensemble models that can capture non-linear feature interactions.
- Outliers in `Amount` were **intentionally not removed** — fraud transactions are themselves statistical outliers, so removing them would delete real signal.
- Fraud transactions were concentrated at lower `Amount` values, consistent with real-world "card testing" fraud behavior.

## Approach

1. **Preprocessing:** `RobustScaler` applied to `Amount` only (robust to outliers), `Time` dropped (no meaningful signal, confirmed via correlation ≈ -0.01), all PCA columns passed through unchanged.
2. **Train/test split:** 80/20, stratified on `Class` to preserve the fraud ratio in both sets.
3. **Handling class imbalance:** Compared multiple strategies —
   - Baseline model (no imbalance handling)
   - `class_weight='balanced'`
   - `SMOTE` oversampling (applied only to training data, never test data, to avoid leakage)
   - `scale_pos_weight` tuning in XGBoost
4. **Model:** XGBoost Classifier within an `imblearn` Pipeline (preprocessing → SMOTE → model), tuned using `RandomizedSearchCV` with `f1` scoring and stratified cross-validation.
5. **Evaluation:** Precision, recall, F1-score, and confusion matrix — **accuracy was intentionally not used** to judge model quality, since it's misleading on this imbalanced dataset (a model predicting "not fraud" every time still scores ~99.8% accuracy).

## A Debugging Lesson Worth Mentioning

Early models showed unexplainably poor precision across every algorithm and imbalance technique tried. Root cause: `ColumnTransformer`'s default `remainder='drop'` behavior was silently dropping all 28 `V`-columns, leaving the model to train on `Amount` alone. Fixed by explicitly setting `remainder='passthrough'`. This was a reminder to debug the data pipeline first when a problem persists across every model tried, not just the model itself.

## Results

| Metric | Class 0 (Normal) | Class 1 (Fraud) |
|---|---|---|
| Precision | ~1.00 | *(see notebook for final tuned numbers)* |
| Recall | ~1.00 | *(see notebook for final tuned numbers)* |

> Update this table with your final tuned model's numbers from the notebook before publishing.

## Setup

```bash
git clone <your-repo-url>
cd fraud-detection
pip install -r requirements.txt
```

Download the dataset via the Kaggle API (or manually from the link above) and place `creditcard.csv` inside a `data/` folder:

```python
import kagglehub
path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
```

Then open `fraud_detection.ipynb` and run all cells.

## Tech Stack

- Python, pandas, NumPy
- scikit-learn (preprocessing, pipelines, model evaluation)
- imbalanced-learn (SMOTE)
- XGBoost
- matplotlib, seaborn (EDA visualizations)

## Future Improvements

- Threshold tuning using `predict_proba` for a better precision-recall tradeoff, rather than the default 0.5 cutoff.
- Feature importance / SHAP analysis to identify which PCA components drive predictions.
- Compare against LightGBM and a Balanced Random Forest.
- Deploy as an interactive demo (Streamlit) with sample transactions.

## Author

Riyanshu Kumar — B.Tech CSE (AI/ML), Greater Noida Institute of Technology
