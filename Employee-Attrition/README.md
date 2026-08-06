# Employee Attrition Prediction

Predicting whether an employee is likely to leave a company, using the IBM HR Analytics Employee Attrition dataset. Built end-to-end: EDA → feature engineering → handling class imbalance → model tuning → threshold optimization → deployment as a Streamlit app.

## 🎯 Problem Statement

Employee attrition is costly for organizations — replacing an employee typically costs 1.5–2x their annual salary. This project builds a classification model to flag employees at risk of leaving, so HR teams can intervene early.

**Challenge:** The dataset is imbalanced (~84% stay, ~16% leave), which makes naive models heavily biased toward predicting "will stay" while missing the employees who actually leave.

## 📊 Dataset

- **Source:** [IBM HR Analytics Employee Attrition Dataset](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) (Kaggle)
- **Size:** 1,470 rows × 35 columns
- **Target:** `Attrition` (Yes/No)

## 🔍 Exploratory Data Analysis — Key Findings

| Observation | Verdict |
|---|---|
| Lower income & fewer years at company → higher attrition | ✅ Strongest predictors |
| Employees who do OverTime leave more | ✅ Strong predictor |
| Greater distance from home → higher attrition | ✅ Moderate signal |
| `EmployeeCount`, `StandardHours`, `Over18` | ❌ Constant columns — dropped, zero signal |
| `PerformanceRating` | ⚠️ Only 2 unique values (3, 4) — weak signal |
| `Education` | ⚠️ Weak/inconsistent relationship with attrition |
| `JobLevel` ↔ `MonthlyIncome` | High multicollinearity (VIF ~11), expected since they're related |

Multicollinearity was checked using **VIF (Variance Inflation Factor)** rather than just a correlation heatmap, since heatmaps only catch pairwise linear relationships. Only `JobLevel` and `MonthlyIncome` showed meaningful multicollinearity — not a concern since the final model is tree-based (XGBoost), which is robust to correlated features.

## 🛠️ Feature Engineering & Preprocessing

- Dropped identifier/constant columns: `EmployeeNumber`, `EmployeeCount`, `StandardHours`, `Over18`
- **Numerical features (22):** scaled with `RobustScaler` (robust to outliers vs. StandardScaler)
- **Categorical features (7):** encoded with `OneHotEncoder(drop='first')`
- **Feature selection:** `SelectFromModel` with a Random Forest estimator, threshold tuned via search (rather than a fixed `'median'` cutoff, which was found to drop too many useful features)
- All steps wrapped in a single `sklearn` `Pipeline` + `ColumnTransformer` to prevent train/test leakage

## ⚖️ Handling Class Imbalance — What Worked (and What Didn't)

This was the most iterative part of the project:

| Approach | Precision (leaving) | Recall (leaving) | F1 |
|---|---|---|---|
| Baseline (no imbalance handling) | 0.48 | 0.33 | 0.39 |
| SMOTE + tuned `scale_pos_weight` (both together) | 0.18 | 0.94 | 0.31 |
| Same, optimizing for F1 instead of recall | 0.20 | 0.91 | 0.33 |
| **Final: fixed `scale_pos_weight` (data ratio), no SMOTE** | **0.44** | **0.64** | **0.52** |

**Key lesson:** combining SMOTE *and* a high `scale_pos_weight` **double-compensates** for imbalance — the model over-corrects and starts flagging almost everyone as "will leave," which tanks precision despite a high recall. Fixing `scale_pos_weight` to the actual class ratio (`~5.2`, computed from the training data) and dropping SMOTE gave a much more balanced, practically usable result.

## 🤖 Model

- **Algorithm:** XGBoost Classifier
- **Tuning:** `RandomizedSearchCV` (60 iterations, 5-fold `StratifiedKFold`, scoring = F1)
- **Imbalance handling:** `scale_pos_weight` fixed to the training set's class ratio
- **Decision threshold:** exposed as a configurable parameter (default 0.5) rather than hardcoded — lets the end user trade off precision vs. recall without retraining

### Final Results (test set)

```
              precision    recall  f1-score   support

           0       0.92      0.85      0.88       247
           1       0.44      0.64      0.52        47

    accuracy                           0.81       294

Confusion Matrix:
[[209  38]
 [ 17  30]]
```

Out of 47 employees who actually left, the model correctly identifies 30 of them (64% recall) — with a reasonable false-positive rate. This threshold can be tuned further from the app depending on business tolerance for false alarms vs. missed cases.

## 🚀 Streamlit App

An interactive app lets you input an employee's profile and get:
- Predicted attrition risk (Yes/No)
- Probability score
- An adjustable decision threshold slider (sidebar) to control the precision/recall trade-off live

### Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 📁 Project Structure
```
employee-attrition-prediction/
├── app.py                  # Streamlit app
├── model.ipynb             # Full analysis: EDA, preprocessing, modeling, tuning
├── pipeline.pkl            # Trained sklearn pipeline (preprocessing + XGBoost)
├── label_encoder.pkl       # LabelEncoder for the target column
├── requirements.txt
└── README.md
```

## 🧰 Tech Stack

`Python` · `pandas` · `scikit-learn` · `XGBoost` · `imbalanced-learn` · `Streamlit` · `statsmodels` (VIF)

## 🔮 Future Improvements

- Add SHAP values for per-prediction explainability (why this specific employee is flagged)
- Try stacking/ensembling multiple models
- Collect more attrition-positive samples if possible — current sample size (237 leavers) limits how far precision can be pushed without more data
