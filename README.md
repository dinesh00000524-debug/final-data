# Customer Churn Prediction – Data Science Capstone

## Overview
This project demonstrates an end-to-end data science workflow for predicting whether a customer may leave a subscription-based service. It includes data preparation, exploratory data analysis, machine-learning model training, evaluation, and business recommendations.

> **Dataset note:** `data/customer_churn.csv` is a synthetic, illustrative dataset created for this portfolio project. It is not real customer information and should not be presented as a real company's records.

## Problem statement
Customer churn can reduce recurring revenue and increase acquisition costs. The goal is to use customer and service attributes to estimate churn risk and identify patterns that can guide retention efforts.

## Project structure
```text
customer_churn_capstone/
├── data/
│   └── customer_churn.csv
├── models/                 # trained model saved here after running
├── reports/                # evaluation outputs saved here
├── src/
│   └── train_model.py
├── notebooks/
│   └── customer_churn_analysis.ipynb
├── requirements.txt
└── README.md
```

## Setup
Python 3.9 or newer is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Run the project
From the project root:

```bash
python src/train_model.py
```

The script cleans the data, performs a stratified train/test split, trains Logistic Regression and Random Forest models, prints evaluation metrics, and saves the best model to `models/best_churn_model.joblib`. A metrics summary is saved to `reports/model_metrics.txt`.

## Notebook
Open `notebooks/customer_churn_analysis.ipynb` in Jupyter Notebook or VS Code to explore the dataset, visualize churn patterns, and review model evaluation.

## Methods
- Data quality checks and median/mode imputation
- Exploratory analysis and visualizations
- One-hot encoding for categorical variables
- Logistic Regression and Random Forest classification
- Accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrix

## Business recommendations
1. Prioritize proactive outreach to customers with short tenure and month-to-month contracts.
2. Review service issues and consider targeted technical-support interventions.
3. Test retention offers for higher-risk customer groups and measure the impact with controlled experiments.
4. Use prediction scores as decision support, not as an automatic basis for customer treatment.

## Limitations and future scope
The dataset is synthetic and intentionally simplified. Results are for learning and demonstration only; they do not establish real-world business performance. Future work could use a verified public dataset, time-based validation, probability calibration, threshold optimization, explainability (for example SHAP), and monitoring for model drift.

## GitHub publishing
Create a new GitHub repository, extract this ZIP, add the files, then commit and push. Do not upload virtual environments or generated model files unless required.
