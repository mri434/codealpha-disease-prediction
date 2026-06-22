# Disease Prediction from Medical Data

Predict the likelihood of diseases from structured patient data using classical ML classification algorithms.

---

## Objective

Build and compare multiple classification models to predict disease presence based on patient features such as symptoms, age, blood test results, and medical history.

---

## Datasets

| Dataset | Source | Features | Samples | Task |
|---|---|---|---|---|
| Heart Disease | UCI ML Repository (Cleveland) | 13 | 303 | Binary: disease / no disease |
| Diabetes | Pima Indians (Kaggle / UCI) | 8 | 768 | Binary: diabetic / not diabetic |
| Breast Cancer | sklearn built-in (UCI) | 30 | 569 | Binary: malignant / benign |

All datasets are loaded **automatically** — no manual download required.

---

## Algorithms Used

- Logistic Regression
- Support Vector Machine (SVM) — RBF kernel
- Random Forest (100 estimators)
- XGBoost

All four algorithms are trained and evaluated on all three datasets.

---

## Project Structure

```
disease-prediction/
│
├── disease_prediction.ipynb   # Main Colab notebook (all cells)
└── README.md
```

---

## Notebook Structure

| Cell | Description |
|---|---|
| 1 | Install dependencies & imports |
| 2 | Load all 3 datasets |
| 3 | EDA — class distribution charts + correlation heatmap |
| 4 | Train all 4 models with 5-fold cross-validation |
| 5 | Summary table (Accuracy, ROC-AUC, CV Mean ± Std) |
| 6 | ROC curves per dataset |
| 7 | Confusion matrices per dataset |
| 8 | Feature importance (Random Forest & XGBoost) |
| 9 | Accuracy comparison bar chart |
| 10 | Classification report — best model per dataset |

---

## Evaluation Metrics

| Metric | Ideal Value | Good Threshold |
|---|---|---|
| Accuracy | 1.0 | > 0.85 |
| ROC-AUC | 1.0 | > 0.90 |
| CV Mean | ≈ Test Accuracy | Gap < 0.05 |
| CV Std | 0.0 | < 0.03 |

---

## How to Run

1. Open [Google Colab](https://colab.research.google.com/)
2. Upload `disease_prediction.ipynb`
3. Click **Runtime → Run All**

No additional setup needed. All datasets are fetched automatically from public URLs.

---

## Dependencies

```
scikit-learn
xgboost
pandas
numpy
matplotlib
seaborn
```

Install via:
```bash
pip install xgboost scikit-learn pandas numpy matplotlib seaborn
```

---

## Key Design Choices

- **Scaling:** Logistic Regression and SVM use `StandardScaler`; Random Forest and XGBoost use raw features (tree models are scale-invariant)
- **Train/Test Split:** 80/20 with stratification to preserve class balance
- **Cross-Validation:** `StratifiedKFold(5)` on training set only
- **Heart Disease target:** Binarized from 0–4 scale (0 = no disease, 1–4 → 1 = disease)

---

## Results Overview

Best performing models (typical results):

| Dataset | Best Model | Accuracy | ROC-AUC |
|---|---|---|---|
| Heart Disease | Random Forest / XGBoost | ~0.85 | ~0.91 |
| Diabetes | XGBoost | ~0.78 | ~0.84 |
| Breast Cancer | SVM / Logistic Regression | ~0.97 | ~0.99 |

*Exact values may vary slightly due to random state and dataset version.*

---

## Tech Stack

- Python 3.x
- Google Colab
- scikit-learn, XGBoost, pandas, matplotlib, seaborn
