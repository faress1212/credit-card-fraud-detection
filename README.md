# Credit Card Fraud Detection

I built this project to practice one thing: how to judge a model when the class you care about is tiny. Fraud is only about 0.17% of the transactions here (492 out of 284,807), so a model that says "legit" every time gets 99.8% accuracy and catches nothing. That was the first lesson for me.

## What I did

- Used the Kaggle credit card dataset (284,807 rows, PCA-transformed features).
- Handled the imbalance with `class_weight="balanced"` instead of SMOTE, because I wanted to keep the data as it is.
- Trained Logistic Regression and Random Forest with scikit-learn.
- Judged both models with ROC-AUC, precision, recall, and F1, not accuracy.

## Results

| Model | ROC-AUC | F1 | Recall | Precision |
|---|---|---|---|---|
| Logistic Regression | 0.9734 | 0.0974 | 0.9184 | 0.0514 |
| Random Forest | 0.9529 | 0.8391 | 0.7449 | 0.9605 |

The interesting part: Logistic Regression looks better on ROC-AUC, but its precision is 5%, which means about 19 false alarms for every real fraud it catches. In a real bank that would be unusable. Random Forest is the model I would actually pick here.

## How to run

```bash
pip install -r requirements.txt
python main.py
```

## What I learned

A single metric can lie to you. The "best" model depends on what a false alarm costs compared to a missed fraud case, and that is a business decision, not just a technical one.
