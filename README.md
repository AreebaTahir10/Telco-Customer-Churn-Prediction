
# 📞 Telco Customer Churn Prediction

An end-to-end **machine learning project** that analyzes customer behavior and predicts telecom customer churn. The project covers exploratory data analysis, data preprocessing, class-imbalance handling, multiple classification algorithms, model evaluation, comparison with and without preprocessing, and business-focused recommendations.

---

## 📌 Project Overview

Customer churn is one of the major challenges faced by telecom companies. Identifying customers who are likely to leave allows businesses to take proactive retention measures before the customer churns.

This project uses the **IBM Telco Customer Churn Dataset** to:

- Analyze customer demographics and service usage
- Identify important factors associated with churn
- Preprocess and transform raw customer data
- Handle class imbalance using **SMOTE**
- Train and compare multiple classification models
- Evaluate models using multiple performance metrics
- Analyze feature importance and model behavior
- Compare model performance before and after preprocessing
- Generate actionable business recommendations

### 🔄 Overall Workflow

```text
Raw Dataset
     │
     ▼
Data Inspection
     │
     ▼
Exploratory Data Analysis
     │
     ▼
Data Cleaning
     │
     ▼
Categorical Encoding
     │
     ▼
SMOTE + Feature Scaling
     │
     ▼
Model Training
     │
     ▼
Model Evaluation
     │
     ▼
Model Comparison
     │
     ▼
Business Insights & Recommendations
````

---

# 🎯 Problem Statement

Telecom companies lose significant revenue when customers discontinue their services.

The objective of this project is to build a machine learning classification system that can:

1. Predict whether a customer is likely to churn.
2. Identify the characteristics associated with customer churn.
3. Compare different machine learning algorithms.
4. Determine whether advanced preprocessing improves model performance.
5. Provide business recommendations that can help reduce customer churn.

The target variable is:

```text
Churn
├── Yes → Customer churned
└── No  → Customer stayed
```

---

# 📊 Dataset

The project uses the **IBM Telco Customer Churn Dataset**.

### Dataset Information

| Attribute     | Value                    |
| ------------- | ------------------------ |
| Dataset       | IBM Telco Customer Churn |
| Customers     | 7,043                    |
| Features      | 21                       |
| Target        | `Churn`                  |
| Problem Type  | Binary Classification    |
| Churn Classes | Yes / No                 |

### Dataset Source

The dataset is publicly available through Kaggle:

**IBM Telco Customer Churn Dataset**

[https://www.kaggle.com/datasets/blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

Download the dataset and place:

```text
Telco-Customer-Churn.csv
```

in the project directory before running the notebook.

---

# 🧾 Dataset Features

The dataset contains customer demographic information, subscribed services, contract details, and billing information.

| Feature Group   | Features / Examples                                                   |
| --------------- | --------------------------------------------------------------------- |
| 👤 Demographics | `gender`, `SeniorCitizen`, `Partner`, `Dependents`                    |
| 📱 Services     | `PhoneService`, `InternetService`, `OnlineSecurity`, `TechSupport`    |
| 💳 Billing      | `MonthlyCharges`, `TotalCharges`, `PaperlessBilling`, `PaymentMethod` |
| 📄 Contract     | `Contract`                                                            |
| ⏱️ Tenure       | `tenure`                                                              |
| 🎯 Target       | `Churn`                                                               |

---

# 📁 Project Structure

```text
telco-customer-churn/
│
├── Telco-Customer-Churn.ipynb
│   └── Main notebook containing the complete analysis
│
├── Telco-Customer-Churn.csv
│   └── Dataset
│
├── requirements.txt
│   └── Required Python packages
│
├── .gitignore
│   └── Git ignored files
│
└── README.md
    └── Project documentation
```

> **Note:** The dataset is not included in the repository if it is excluded through `.gitignore`. Download it separately from Kaggle.

---

# 📚 Notebook Structure

The notebook is organized into **5 major analytical parts**, beginning with a baseline model and progressing toward advanced preprocessing, evaluation, and business insights.

---

## 0️⃣ Part 0 — Baseline Analysis Without Preprocessing

The first stage establishes a baseline by training models using the raw/encoded dataset without applying advanced preprocessing techniques such as SMOTE and feature scaling.

### Purpose

This provides a reference point for measuring how much performance changes after applying advanced preprocessing.

### Baseline Workflow

```text
Dataset
   │
   ▼
Basic Cleaning
   │
   ▼
Encoding
   │
   ▼
Train/Test Split
   │
   ▼
Classification Models
   │
   ▼
Baseline Results
```

---

# 🔍 1️⃣ Part 1 — Exploratory Data Analysis & Advanced Preprocessing

## Dataset Inspection

The dataset is first inspected for:

* Dataset dimensions
* Data types
* Missing values
* Duplicate records
* Unique values
* Target distribution
* Numerical and categorical variables

---

## 📊 Exploratory Data Analysis

The project performs extensive EDA to understand customer behavior and identify patterns related to churn.

### Churn Distribution

The dataset is imbalanced:

```text
Non-Churned Customers  ≈ 73%
Churned Customers      ≈ 27%
```

This imbalance is important because a model could achieve high accuracy by mostly predicting the majority class while performing poorly on churned customers.

---

## 👤 Demographic Analysis

The project analyzes churn based on:

* Gender
* Senior citizen status
* Partner status
* Dependents

This helps determine whether demographic characteristics are associated with customer retention.

---

## ⏱️ Tenure Analysis

Customer tenure is analyzed using:

* Histograms
* Distribution plots
* Boxplots
* Churn comparisons

The analysis investigates whether newer customers have a higher probability of leaving the company.

---

## 📱 Service Analysis

The project analyzes the relationship between churn and services such as:

* Phone Service
* Internet Service
* Online Security
* Tech Support
* Online Backup
* Device Protection
* Streaming Services

---

## 💳 Billing Analysis

Billing-related variables are investigated, including:

* Monthly Charges
* Total Charges
* Contract Type
* Payment Method
* Paperless Billing

---

# 🧹 Advanced Preprocessing

The following preprocessing techniques are applied.

### 1. Remove Customer ID

`customerID` is removed because it is an identifier rather than a predictive feature.

```text
customerID → Removed
```

### 2. Convert Total Charges

`TotalCharges` is converted from text to numeric format and missing/invalid values are handled.

### 3. Categorical Encoding

Categorical variables are converted into numerical representations so they can be processed by machine learning algorithms.

### 4. SMOTE

**Synthetic Minority Oversampling Technique (SMOTE)** is used to address the imbalance between churned and non-churned customers.

```text
Original Dataset

No Churn  █████████████████████████████
Churn     ███████████

             ↓ SMOTE

Balanced Training Data

No Churn  █████████████████████████████
Churn     █████████████████████████████
```

### 5. StandardScaler

Numerical features are standardized so that models sensitive to feature scale, particularly SVM and Logistic Regression, can perform effectively.

---

# 🤖 2️⃣ Part 2 — Machine Learning Models

Multiple classification approaches are trained and compared.

## Models Implemented

| # | Model                 | Configuration                      |
| - | --------------------- | ---------------------------------- |
| 1 | Logistic Regression   | `max_iter=1000`                    |
| 2 | Decision Tree         | `random_state=42`                  |
| 3 | Random Forest         | `random_state=42`                  |
| 4 | Rule-Based Classifier | Rules extracted from Decision Tree |
| 5 | SVM — Linear          | `kernel='linear'`                  |
| 6 | SVM — RBF             | `kernel='rbf'`                     |
| 7 | SVM — Polynomial      | `kernel='poly', degree=3`          |

---

## 📈 Logistic Regression

Used as a baseline linear classification model.

Advantages:

* Simple
* Interpretable
* Efficient
* Provides a strong baseline for binary classification

---

## 🌳 Decision Tree

A Decision Tree is used to capture non-linear relationships between customer characteristics and churn.

It also provides an interpretable structure that can be converted into human-readable decision rules.

---

## 🌲 Random Forest

Random Forest combines multiple decision trees to improve generalization and handle non-linear relationships.

It is also used for:

* Feature importance analysis
* Identifying important churn drivers

---

## 📋 Rule-Based Classifier

Decision Tree rules are extracted and represented as a rule-based classifier.

This provides a more interpretable way to understand how combinations of customer characteristics can indicate churn.

---

## ⚙️ Support Vector Machines

Three SVM variants are evaluated:

### Linear SVM

```text
kernel = linear
```

### RBF SVM

```text
kernel = rbf
```

### Polynomial SVM

```text
kernel = poly
degree = 3
```

The three kernels are compared to determine which performs best for this dataset.

---

# 📊 3️⃣ Part 3 — Model Evaluation & Analysis

Each model is evaluated using multiple classification metrics.

## Evaluation Metrics

| Metric    | Purpose                                               |
| --------- | ----------------------------------------------------- |
| Accuracy  | Overall percentage of correct predictions             |
| Precision | Percentage of predicted churners who actually churned |
| Recall    | Percentage of actual churners correctly identified    |
| F1 Score  | Balance between Precision and Recall                  |

### Why F1 Score?

Since customer churn is an imbalanced classification problem, **F1 Score** is particularly important.

A model that simply predicts "No Churn" for most customers may have good accuracy but poor churn detection.

---

# 🔲 Confusion Matrix

Confusion matrices are generated for the trained models to analyze:

* True Positives
* True Negatives
* False Positives
* False Negatives

```text
                  Predicted
                No       Yes
Actual No      TN        FP
Actual Yes     FN        TP
```

This helps identify how effectively each model detects actual churners.

---

# 📉 Overfitting Analysis

Training and testing performance are compared to identify possible overfitting.

```text
Training Performance
        │
        ▼
Testing Performance
        │
        ▼
Performance Gap
        │
        ▼
Overfitting Analysis
```

---

# 🌟 Feature Importance

Feature importance is analyzed using:

* Decision Tree
* Random Forest

This helps identify which customer characteristics contribute most to churn predictions.

---

# ⚖️ SVM Kernel Comparison

The project compares:

```text
Linear SVM
     │
     ├── RBF SVM
     │
     └── Polynomial SVM
```

Their performance is compared using:

* Accuracy
* Precision
* Recall
* F1 Score

---

# 🔄 4️⃣ Part 4 — Preprocessing vs No-Preprocessing

One of the main objectives of the project is to evaluate the impact of advanced preprocessing.

Two approaches are compared:

### Without Advanced Preprocessing

```text
Raw Data
   ↓
Encoding
   ↓
Model
```

### With Advanced Preprocessing

```text
Raw Data
   ↓
Cleaning
   ↓
Encoding
   ↓
SMOTE
   ↓
StandardScaler
   ↓
Model
```

The results are compared side-by-side to determine how preprocessing affects classification performance.

---

# 🏆 Key Results

The advanced preprocessing pipeline produced the strongest overall results for the SVM Linear model.

| Model               | Accuracy |     F1 Score |
| ------------------- | -------: | -----------: |
| Logistic Regression |     ~80% |        ~0.57 |
| Decision Tree       |     ~72% |        ~0.52 |
| Random Forest       |     ~79% |        ~0.55 |
| SVM Linear          |     ~80% | **~0.57** 🏆 |
| SVM RBF             |     ~79% |        ~0.55 |
| SVM Polynomial      |     ~78% |        ~0.54 |

### 🥇 Best Performing Model

**SVM with Linear Kernel**

```text
Accuracy ≈ 80%
F1 Score ≈ 0.5723
```

The Linear SVM achieved the highest F1 Score among the evaluated models after advanced preprocessing.

> Exact results may vary slightly depending on library versions, train/test splits, and execution environment.

---

# 🔎 Key Findings

The analysis identified several important patterns associated with customer churn.

### 📄 1. Contract Type

Contract type is one of the strongest churn-related factors.

Customers on **month-to-month contracts** show considerably higher churn compared with customers on longer-term contracts.

---

### ⏱️ 2. Customer Tenure

Customers with shorter tenure are more likely to churn.

```text
Short Tenure → Higher Churn Risk
Long Tenure  → Lower Churn Risk
```

This suggests that the early customer lifecycle is an important retention window.

---

### 💰 3. Monthly Charges

Customers with relatively high monthly charges show increased churn tendencies.

This indicates that pricing and perceived value can influence retention.

---

### 🌐 4. Internet Service

Customers using **fiber optic internet** show higher churn compared with some other internet-service groups in the dataset.

This may indicate opportunities for service-quality analysis, pricing review, or customer support improvements.

---

### 🔐 5. Security & Support Services

Customers without services such as:

* Online Security
* Tech Support

show higher churn tendencies.

Additional support and security services may therefore contribute to customer retention.

---

# 💼 5️⃣ Business Recommendations

## 1. Promote Long-Term Contracts

Encourage month-to-month customers to move toward annual or two-year contracts.

Possible strategies:

* Contract discounts
* Loyalty benefits
* Upgrade incentives
* Reduced switching costs

---

## 2. Focus on New Customers

Customers in their early months should receive additional retention attention.

Possible strategies:

* Welcome programs
* Early satisfaction surveys
* Dedicated onboarding
* First-year loyalty incentives

---

## 3. Review High Monthly Charges

Customers with high monthly bills should be monitored for dissatisfaction.

Possible strategies:

* Personalized plans
* Loyalty discounts
* Bundled services
* Value-added packages

---

## 4. Improve Support & Security Adoption

Encourage customers to use:

* Online Security
* Tech Support
* Online Backup
* Device Protection

These services can increase perceived value and strengthen customer engagement.

---

## 5. Build a Churn Monitoring System

The trained model could eventually be integrated into a business dashboard that assigns customers a churn-risk score.

```text
Customer Data
     │
     ▼
ML Model
     │
     ▼
Churn Probability
     │
     ├── 🟢 Low Risk
     ├── 🟡 Medium Risk
     └── 🔴 High Risk
             │
             ▼
       Retention Action
```

---

# 🛠️ Tech Stack

| Technology       | Purpose                         |
| ---------------- | ------------------------------- |
| Python           | Main programming language       |
| Pandas           | Data loading and manipulation   |
| NumPy            | Numerical operations            |
| Matplotlib       | Data visualization              |
| Seaborn          | Statistical visualization       |
| Scikit-learn     | Machine learning and evaluation |
| imbalanced-learn | SMOTE class balancing           |
| Jupyter Notebook | Development environment         |

---

# 📦 Requirements

Install the required dependencies using:

```bash
pip install -r requirements.txt
```

Key packages:

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn
jupyter
```

---

# 🚀 Quick Start

## Option 1 — Google Colab

1. Upload the notebook to Google Colab.
2. Download the IBM Telco Customer Churn dataset.
3. Upload:

```text
Telco-Customer-Churn.csv
```

to the Colab session.

4. Run all notebook cells:

```text
Runtime → Run all
```

---

## Option 2 — Run Locally

### Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/telco-customer-churn.git
cd telco-customer-churn
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Add Dataset

Place the downloaded dataset in the project directory:

```text
telco-customer-churn/
│
├── Telco-Customer-Churn.csv
├── Telco-Customer-Churn.ipynb
├── requirements.txt
└── README.md
```

### Launch Notebook

```bash
jupyter notebook Telco-Customer-Churn.ipynb
```

or:

```bash
jupyter lab
```

Then open:

```text
Telco-Customer-Churn.ipynb
```

and run the cells sequentially.

---

# 📋 Project Deliverables

* [x] Dataset inspection
* [x] Data cleaning
* [x] Exploratory Data Analysis
* [x] Churn distribution analysis
* [x] Customer demographic analysis
* [x] Service analysis
* [x] Billing analysis
* [x] Feature preprocessing
* [x] Categorical encoding
* [x] SMOTE class balancing
* [x] StandardScaler normalization
* [x] Logistic Regression
* [x] Decision Tree
* [x] Random Forest
* [x] Rule-Based Classification
* [x] Linear SVM
* [x] RBF SVM
* [x] Polynomial SVM
* [x] Confusion matrices
* [x] Accuracy analysis
* [x] Precision analysis
* [x] Recall analysis
* [x] F1 Score comparison
* [x] Feature importance analysis
* [x] Overfitting analysis
* [x] Preprocessing vs no-preprocessing comparison
* [x] Best model selection
* [x] Business insights
* [x] Business recommendations

---

# 🔮 Future Enhancements

The project can be extended into a production-oriented churn prediction system.

### 🌐 Interactive Dashboard

Build a Streamlit or Power BI dashboard for:

* Customer churn probability
* High-risk customer identification
* Churn trends
* Customer segmentation
* Model performance monitoring

### 🤖 Advanced Models

Experiment with:

* XGBoost
* LightGBM
* CatBoost
* Neural Networks
* Ensemble methods

### 🎯 Probability-Based Retention

Instead of only predicting Yes/No, generate a churn probability:

```text
Customer A → 12% → Low Risk
Customer B → 48% → Medium Risk
Customer C → 87% → High Risk
```

### 🔄 Automated Prediction Pipeline

Create a pipeline that automatically:

```text
New Customer Data
       ↓
Preprocessing
       ↓
Trained Model
       ↓
Churn Probability
       ↓
Risk Category
       ↓
Retention Recommendation
```

---

# 📌 Important Notes

* The dataset must be downloaded separately from Kaggle.
* `customerID` is excluded from model training because it is an identifier.
* SMOTE should be applied only to the training data to avoid data leakage.
* Scaling is particularly important for distance/optimization-based algorithms such as SVM and Logistic Regression.
* F1 Score is emphasized because the dataset contains a significant class imbalance.
* Model performance can vary slightly depending on the train/test split and package versions.

---

# 🎓 Academic Context

This project demonstrates a complete machine learning workflow, from raw real-world data to model evaluation and business interpretation.

It combines:

```text
Data Science
     +
Exploratory Data Analysis
     +
Data Preprocessing
     +
Machine Learning
     +
Model Evaluation
     +
Business Intelligence
```

The project emphasizes not only predictive performance but also **understanding why customers churn and how the predictions can support business decisions**.

---

# 👤 Author

**Areeba Tahir**

BS Data Science
COMSATS University Islamabad

---

<div align="center">

### 📞 Telco Customer Churn Prediction

**Analyze → Preprocess → Predict → Evaluate → Retain**

⭐ Built as an end-to-end machine learning project for customer churn analysis.

</div>
