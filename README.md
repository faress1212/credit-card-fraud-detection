# Credit Card Fraud Detection

A Data Science project for detecting fraudulent credit card transactions using Machine Learning, with a focus on evaluating models the way they'd actually need to be judged in production — not just by a single headline metric.

## Problem

Detect fraudulent credit card transactions in a dataset where fraud accounts for only **0.17%** of all records (492 out of 284,807 transactions). A model that predicts "legitimate" for every single transaction would score 99.8% accuracy — while catching zero fraud. That makes this fundamentally a problem of finding a small, rare signal without drowning the system in false alarms.

## Why It's Non-Trivial

Extreme class imbalance breaks standard evaluation. Accuracy is meaningless here, so the project instead relies on ROC-AUC, Precision, Recall, and F1-Score. But even that isn't the full story: the two models trained in this project, Logistic Regression and Random Forest, scored nearly identically on ROC-AUC (0.9734 vs 0.9529) — yet that single number hid a massive difference in how usable each model actually is in practice. Picking a "best model" by ROC-AUC alone would have been the wrong call.

## Approach

- **Dataset:** Kaggle credit card transactions — 284,807 rows, 31 features (PCA-transformed)
- **Class imbalance:** handled via `class_weight="balanced"` on both models (no SMOTE)
- **Models trained:** Logistic Regression and Random Forest (scikit-learn)
- **Evaluation:** ROC-AUC, Precision, Recall, and F1-Score — accuracy was intentionally not used as a decision metric
- **Pipeline:** modular structure — data loading & quality checks, preprocessing, model training/evaluation, EDA visualization — all runnable end-to-end via `main.py`

## Result

|         Model        | ROC-AUC |   F1   | Recall | Precision |
|----------------------|---------|--------|--------|-----------|
| Logistic Regression  |  0.9734 | 0.0974 | 0.9184 |   0.0514  |
|    Random Forest     |  0.9529 | 0.8391 | 0.7449 |   0.9605  |

Logistic Regression edges out Random Forest on ROC-AUC — but at 5% precision, it flags roughly **19 false alarms for every real fraud case it catches**, which makes it impractical to deploy as-is. Random Forest, despite the lower ROC-AUC, is the actually usable model here: **96% precision** while still catching **74%** of real fraud cases, with a far more balanced F1-score (0.84 vs 0.10).

**Classification report (Logistic Regression):**

```
              precision    recall  f1-score   support
     Normal       1.00      0.97      0.99     56864
      Fraud       0.05      0.92      0.10        98

Confusion Matrix:
[[55204  1660]
 [    8    90]]
```

## What I'd Improve

- Tune the classification threshold instead of relying on the default 0.5 — precision and recall trade off sharply at this level of class imbalance, and the right threshold depends on the real cost of a false alarm vs. a missed fraud case
- Evaluate with a cost-sensitive metric that reflects that business tradeoff directly, rather than optimizing for ROC-AUC alone
- Explore ensemble or threshold-calibrated variants of Logistic Regression to see if its recall advantage can be kept while precision is brought closer to Random Forest's

## Tech Stack

Python, scikit-learn, pandas, matplotlib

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

1. Dataset from **Kaggle** (see `data/README.md`) in:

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