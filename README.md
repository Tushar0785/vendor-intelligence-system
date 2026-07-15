# Vendor Intelligence System

A machine learning-powered analytics platform for procurement and vendor management that helps organizations:

- Predict freight costs before invoice processing.
- Automatically flag potentially risky invoices for manual review.

The system combines machine learning, feature engineering, SQLite, and Streamlit to provide actionable insights from vendor and purchasing data.

---

## Problem Statement

Organizations processing large volumes of purchase orders and vendor invoices face two major challenges:

### 1. Freight Cost Estimation
Unexpected freight costs can significantly impact budgets and profitability. Businesses need accurate freight cost estimates to improve planning, forecasting, and vendor negotiations.

### 2. Invoice Risk Detection
Manual invoice auditing is time-consuming and difficult to scale. Invoice discrepancies, unusual delays, and inconsistencies between purchase and invoice records may indicate operational inefficiencies or risky transactions.

The Vendor Intelligence System addresses both problems using machine learning models trained on historical procurement and vendor invoice data.

---

## Solution Overview

The system provides two core capabilities:

### Freight Cost Prediction
Predicts expected freight cost using procurement and invoice-related features.

The system trains multiple regression models and automatically selects the best-performing model based on evaluation metrics.

Models evaluated:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

Evaluation Metrics:

- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- R² Score

---

### Invoice Risk Flagging
Predicts whether an invoice should be flagged for manual review.

The model uses engineered features derived from invoice records and purchase history.

Model used:

- Random Forest Classifier

Preprocessing:

- StandardScaler

Evaluation Metrics:

- Precision
- Recall
- F1 Score
- Accuracy
- Classification Report

---

## Features

- Automated model selection for freight prediction.
- Feature engineering using procurement and invoice records.
- Invoice anomaly detection using machine learning.
- Interactive Streamlit interface.
- SQLite-based data storage.
- Modular and reusable project structure.

---

## Tech Stack

### Programming Language
- Python

### Data Processing
- Pandas
- NumPy

### Machine Learning
- Scikit-Learn
- Joblib

### Database
- SQLite

### Visualization and UI
- Streamlit
- Plotly

---

## Project Structure

```text
vendor-intelligence-system/
│
├── Freight Cost Prediction/
│   ├── models/
│   ├── data_preprocessing.py
│   ├── model_evaluation.py
│   └── train.py
│
├── Invoice Flagging/
│   ├── models/
│   ├── flagging_data_preprocessing.py
│   ├── flagging_model_evaluation.py
│   └── flagging_train.py
│
├── Inferencing/
│   ├── predict_freight.py
│   └── predict_invoice_flagging.py
│
├── ui/
│   └── app.py
│
├── notebooks/
│
├── README.md
└── requirements.txt
```

---

## Streamlit Application

The application provides a simple interface where users can:

1. Select one of the available models:
   - Freight Cost Prediction
   - Invoice Risk Flagging

2. Provide the required input values.

3. Obtain predictions instantly.

---

## Example Workflow

### Freight Prediction

- Select **Freight Cost Prediction**
- Enter shipment details
- Click **Predict**
- Receive estimated freight cost

### Invoice Flagging

- Select **Invoice Risk Flagging**
- Enter invoice information
- Click **Predict**
- Receive invoice risk prediction

---

## Future Improvements

- Hyperparameter tuning using GridSearchCV
- Explainable AI using SHAP values
- Vendor risk scoring
- Real-time inference APIs using FastAPI
- Cloud deployment using Docker and AWS

---

## Author

**Tushar Krishna Biswas**

B.Tech CSE (Data Science)  
Indian Institute of Information Technology Nagpur

GitHub: https://github.com/Tushar0785
