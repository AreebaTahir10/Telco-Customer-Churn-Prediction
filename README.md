# Telco Customer Churn Prediction

A complete **end-to-end machine learning project** for predicting customer churn in a telecom company — covering exploratory data analysis, advanced preprocessing, multiple classifier training, and business recommendations.

---

## Problem Statement

Customer churn (customers leaving a service) costs telecom companies millions annually. This project builds and compares multiple ML models to predict which customers are likely to churn, enabling proactive retention strategies.

---

## Dataset

**IBM Telco Customer Churn Dataset**
- **Rows:** 7,043 customers
- **Features:** 21 (demographics, services subscribed, billing info)
- **Target:** `Churn` — Yes / No

| Feature Group | Examples |
|---|---|
| Demographics | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| Services | `PhoneService`, `InternetService`, `OnlineSecurity`, `TechSupport` |
| Billing | `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |
| Tenure | `tenure` (months with company) |

> **Download the dataset:** [IBM Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
>
> Save it as `Telco-Customer-Churn.csv` in the same folder as the notebook before running.

---

## Project Structure

```
telco-customer-churn/
├── Telco-Customer-Churn.ipynb    ← main notebook (all 5 parts)
├── Telco-Customer-Churn.csv      ← dataset (download separately)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Notebook Overview — 5 Parts

### Part 0 — Analysis WITHOUT Preprocessing (Baseline)
Trains models on raw encoded data (no scaling, no SMOTE) to establish a baseline for comparison.

### Part 1 — EDA & Advanced Preprocessing
- **Dataset Loading & Inspection** — shape, dtypes, missing values, duplicates
- **Exploratory Data Analysis (EDA):**
  - Churn distribution (class imbalance: ~73% No, ~27% Yes)
  - Demographics: Gender, SeniorCitizen vs Churn
  - Tenure distribution and boxplots
  - Service usage: InternetService, PhoneService, OnlineSecurity, TechSupport
  - Billing: MonthlyCharges, TotalCharges, Contract type, PaymentMethod
- **Preprocessing Pipeline:**
  - Drop `customerID` (identifier, not a feature)
  - Convert `TotalCharges` to numeric, handle NaNs
  - Label Encoding for all categorical variables
  - SMOTE (Synthetic Minority Oversampling) to fix class imbalance
  - StandardScaler for feature normalization

### Part 2 — Model Training (6 Models)
| # | Model | Key Config |
|---|---|---|
| 1 | Logistic Regression | `max_iter=1000` |
| 2 | Decision Tree | `random_state=42` |
| 3 | Random Forest | `random_state=42` |
| 4 | Rule-Based Classifier | Rules extracted from Decision Tree |
| 5 | SVM — Linear Kernel | `kernel='linear'` |
| 6 | SVM — RBF Kernel | `kernel='rbf'` |
| 7 | SVM — Polynomial Kernel | `kernel='poly', degree=3` |

### Part 3 — Evaluation & Analysis
- Accuracy, Precision, Recall, F1 Score for all models
- Confusion matrices
- Overfitting analysis (train vs test accuracy gap)
- Feature importance (Decision Tree + Random Forest)
- SVM kernel comparison
- Best performer identification (by F1 Score)

### Part 4 — Preprocessing vs No-Preprocessing Comparison
Side-by-side comparison of model performance with and without advanced preprocessing to quantify the impact.

### Part 5 — Insights & Business Recommendations
- Key churn drivers identified
- Actionable recommendations for the business

---

## Key Results

| Model | Accuracy | F1 Score |
|---|---|---|
| Logistic Regression | ~80% | ~0.57 |
| Decision Tree | ~72% | ~0.52 |
| Random Forest | ~79% | ~0.55 |
| SVM Linear | ~80% | **~0.57** ← Best |
| SVM RBF | ~79% | ~0.55 |
| SVM Polynomial | ~78% | ~0.54 |

> **Best Model:** SVM with Linear Kernel (with advanced preprocessing) — highest F1 Score of ~0.5723

---

## Key Findings

- **Contract type** is the strongest churn predictor — month-to-month customers churn far more than annual/two-year contract customers
- **Tenure** strongly inversely correlates with churn — new customers are at highest risk
- **Monthly charges** above a threshold significantly increase churn probability
- **Fiber optic internet** customers churn more than DSL customers
- **Preprocessing matters** — SMOTE + StandardScaler consistently improve F1 Score across all models

---

## Business Recommendations

1. **Promote long-term contracts** — offer discounts to convert month-to-month customers to annual plans
2. **Target new customers** — implement proactive retention for first 12 months (highest risk window)
3. **Review high-charge segments** — consider value-adds or loyalty rewards for high monthly-charge customers
4. **Enhance security services** — customers without OnlineSecurity and TechSupport churn more

---

## Quick Start

### Run on Google Colab

1. Click the badge to open:

   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/telco-customer-churn/blob/main/Telco-Customer-Churn.ipynb)

   > Replace `YOUR_USERNAME` with your GitHub username.

2. Upload `Telco-Customer-Churn.csv` to the Colab session:
   - Click the **Files icon** (📁) in the left sidebar
   - Click the **Upload icon** and select the CSV file

3. Run all cells: **Runtime → Run all**

### Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/telco-customer-churn.git
cd telco-customer-churn

pip install -r requirements.txt

# Place Telco-Customer-Churn.csv in this folder, then:
jupyter notebook Telco-Customer-Churn.ipynb
```

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn   # for SMOTE
jupyter
```

See `requirements.txt` for pinned versions.

---

## Tech Stack

| Tool | Purpose |
|---|---|
| `pandas` | Data loading, cleaning, manipulation |
| `numpy` | Numerical operations |
| `matplotlib` + `seaborn` | Visualizations (15+ plots) |
| `scikit-learn` | ML models, preprocessing, evaluation |
| `imbalanced-learn` | SMOTE for class imbalance |

---

## License

MIT License — see [LICENSE](LICENSE)
