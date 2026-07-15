"""
تدريب وتقييم موديلات كشف الاحتيال.

بنستخدم موديلين جاهزين من sklearn:
- Logistic Regression: موديل بسيط وسريع، كويس كنقطة بداية (baseline).
- Random Forest: موديل أقوى شوية، بيقدر يمسك علاقات غير خطية.

استخدمنا class_weight="balanced" في الاتنين عشان نعوض إن البيانات
غير متوازنة (حالات الاحتيال قليلة جدًا) من غير ما نحتاج SMOTE.
"""

import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils.config import MODELS_DIR, RANDOM_STATE


def get_models(random_state: int = RANDOM_STATE) -> dict:
    """
    تجهيز قاموس بالموديلات اللي هنستخدمها (لسه مش متدربة).

    Args:
        random_state (int): رقم ثابت لإعادة إنتاج نفس النتيجة.

    Returns:
        dict: اسم الموديل -> الموديل نفسه (غير مدرب).
    """
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            class_weight="balanced", n_estimators=100, random_state=random_state
        ),
    }


def train_model(model, X_train, y_train):
    """
    تدريب موديل واحد على بيانات التدريب.

    Args:
        model: موديل sklearn غير مدرب.
        X_train: خصائص التدريب.
        y_train: القيم الحقيقية للتدريب.

    Returns:
        الموديل بعد التدريب.
    """
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test) -> dict:
    """
    حساب مقاييس التقييم المناسبة للبيانات الغير متوازنة.

    Args:
        model: موديل مدرب.
        X_test: خصائص الاختبار.
        y_test: القيم الحقيقية للاختبار.

    Returns:
        dict: roc_auc, f1, recall, precision
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        "roc_auc": roc_auc_score(y_test, y_proba),
        "f1": f1_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
    }


def build_performance_table(models: dict, X_test, y_test) -> pd.DataFrame:
    """
    بناء جدول يقارن أداء كل الموديلات مع بعض.

    Args:
        models (dict): اسم الموديل -> موديل مدرب.
        X_test: خصائص الاختبار.
        y_test: القيم الحقيقية للاختبار.

    Returns:
        pd.DataFrame: جدول المقارنة.
    """
    results = {name: evaluate_model(model, X_test, y_test) for name, model in models.items()}
    return pd.DataFrame(results).T


def print_detailed_report(model, X_test, y_test) -> None:
    """
    طباعة تقرير تفصيلي (classification report + confusion matrix) لموديل واحد.

    Args:
        model: موديل مدرب.
        X_test: خصائص الاختبار.
        y_test: القيم الحقيقية للاختبار.
    """
    y_pred = model.predict(X_test)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["عادي", "احتيال"]))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


def save_model(model, filename: str) -> None:
    """
    حفظ موديل مدرب كملف .pkl في فولدر models/

    Args:
        model: موديل مدرب.
        filename (str): اسم الملف، مثلاً "random_forest.pkl"
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, filename)
    joblib.dump(model, path)
    print(f"تم حفظ الموديل في: {path}")
