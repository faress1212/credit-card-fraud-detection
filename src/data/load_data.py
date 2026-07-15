"""
تحميل بيانات معاملات البطاقات الائتمانية، وعمل فحص سريع لجودة البيانات.

الداتاسيت المستخدمة: Credit Card Fraud Detection من Kaggle (MLG-ULB)
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
"""

import os

import pandas as pd

from src.utils.config import RAW_DATA_PATH


def load_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    """
    تحميل ملف الـ CSV وتحويله لـ DataFrame.

    Args:
        path (str): مسار ملف creditcard.csv (افتراضيًا data/raw/creditcard.csv)

    Returns:
        pd.DataFrame: البيانات الخام كما هي.

    Raises:
        FileNotFoundError: لو الملف مش موجود، مع توضيح إزاي تحمله.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"الملف مش موجود في '{path}'.\n"
            "حمّل الداتاسيت من Kaggle:\n"
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            "وحط ملف 'creditcard.csv' جوه فولدر data/raw/"
        )
    return pd.read_csv(path)


def check_data_quality(df: pd.DataFrame) -> None:
    """
    فحص سريع لجودة البيانات: الشكل، القيم الفارغة، توزيع الفئات.

    Args:
        df (pd.DataFrame): البيانات اللي فيها عمود 'Class'.
    """
    print("DataSet Shape:", df.shape)

    missing_values = df.isnull().sum().sum()
    print(f"\nNumber of Null Values: {missing_values}")

    print("\nCategories Distribution (0 = Normal, 1 = scam):")
    print(df["Class"].value_counts())

    fraud_pct = df["Class"].mean() * 100
    print(f"\Scam Percentage: {fraud_pct:.4f}%")
