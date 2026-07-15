"""
تجهيز البيانات قبل التدريب: تقسيمها إلى Train / Test.

ملحوظة: مش بنستخدم SMOTE هنا عشان نخلي المشروع بسيط.
بدل ما نعمل oversampling للبيانات، هنعتمد على class_weight="balanced"
جوه الموديل نفسه (موجودة في src/models/train_models.py) عشان تساعد
الموديل يتعامل مع إن عدد حالات الاحتيال قليل جدًا مقارنة بالمعاملات العادية.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.config import RANDOM_STATE, TARGET_COLUMN, TEST_SIZE


def split_data(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
):
    """
    تقسيم البيانات إلى Train / Test بطريقة stratified.

    استخدمنا stratify=y عشان البيانات غير متوازنة جدًا (نسبة الاحتيال
    حوالي 0.17% بس)، فلو قسمنا عشوائي ممكن الـ test set يطلع فيه
    عدد قليل جدًا (أو صفر) من حالات الاحتيال.

    Args:
        df (pd.DataFrame): البيانات كاملة.
        target_col (str): اسم عمود الهدف (Class).
        test_size (float): نسبة بيانات الاختبار.
        random_state (int): رقم ثابت عشان النتيجة تكون قابلة للتكرار.

    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    X = df.drop(target_col, axis=1)
    y = df[target_col]

    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
