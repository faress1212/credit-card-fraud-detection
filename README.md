# Credit Card Fraud Detection

A simple Data Science project for detecting fraudulent credit card transactions using Machine Learning.

## Project Overview

The dataset contains credit card transactions, where each transaction is labeled as:

- `0` → Legitimate transaction
- `1` → Fraudulent transaction

One of the main challenges of this dataset is its **highly imbalanced class distribution**. Fraudulent transactions account for only about **0.17%** of all records.

Because of this imbalance, **Accuracy** alone is not a reliable evaluation metric. Instead, the project focuses on metrics such as **ROC-AUC**, **Precision**, **Recall**, and **F1-Score**.

## Project Structure

```text
credit-card-fraud-detection/
├── data/
│   ├── raw/                    # Place creditcard.csv here
│   └── README.md
├── src/
│   ├── data/
│   │   └── load_data.py        # Load the dataset and perform data quality checks
│   ├── features/
│   │   └── preprocessing.py    # Train/test split
│   ├── models/
│   │   └── train_models.py     # Train, evaluate, and save models
│   ├── visualization/
│   │   └── eda_plots.py        # Exploratory Data Analysis (EDA)
│   └── utils/
│       └── config.py           # Project paths and constants
├── models/                     # Saved models (.pkl)
├── reports/figures/            # Saved visualizations
├── main.py                     # Runs the complete pipeline
└── requirements.txt
```

## How to Run

1. Download the dataset from **Kaggle** (see `data/README.md`) and place it in:

   ```
   data/raw/creditcard.csv
   ```

2. Install the required dependencies:

   ```
   pip install -r requirements.txt
   ```

3. Run the project:

   ```
   python main.py
   ```

## Models Used

The project uses machine learning models from the **scikit-learn** library (not implemented from scratch):

- **Logistic Regression** – A simple and efficient baseline model for binary classification.
- **Random Forest** – A more powerful ensemble model capable of capturing complex relationships between features.

Both models are trained using `class_weight="balanced"` to better handle the class imbalance without requiring additional techniques such as **SMOTE**.

## Evaluation Metrics

Since the dataset is highly imbalanced, the models are evaluated using the following metrics:

- **ROC-AUC** – Measures the model's overall ability to distinguish between fraudulent and legitimate transactions.
- **Precision** – Of all transactions predicted as fraud, how many were actually fraudulent?
- **Recall** – Of all actual fraudulent transactions, how many did the model correctly identify?
- **F1-Score** – The harmonic mean of Precision and Recall, providing a balanced evaluation of both metrics.