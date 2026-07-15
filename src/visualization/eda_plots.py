"""
رسومات استكشاف البيانات (EDA) لمشروع كشف الاحتيال.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

from src.utils.config import FIGURES_DIR


def plot_class_distribution(df: pd.DataFrame, save: bool = True) -> None:
    """
    رسم بياني لعدد المعاملات العادية مقابل معاملات الاحتيال.

    Args:
        df (pd.DataFrame): البيانات، لازم تحتوي على عمود 'Class'.
        save (bool): لو True، يحفظ الرسمة في reports/figures/
    """
    counts = df["Class"].value_counts()
    counts.plot(kind="bar", color=["steelblue", "crimson"])
    plt.title("توزيع الفئات (0 = عادي، 1 = احتيال)")
    plt.xlabel("Class")
    plt.ylabel("العدد")
    plt.tight_layout()

    if save:
        os.makedirs(FIGURES_DIR, exist_ok=True)
        plt.savefig(os.path.join(FIGURES_DIR, "class_distribution.png"), bbox_inches="tight")
    plt.show()


def plot_amount_distribution(df: pd.DataFrame, save: bool = True) -> None:
    """
    مقارنة توزيع قيمة المعاملة (Amount) بين المعاملات العادية والاحتيالية.

    Args:
        df (pd.DataFrame): البيانات، لازم تحتوي على 'Amount' و 'Class'.
        save (bool): لو True، يحفظ الرسمة في reports/figures/
    """
    fraud = df[df["Class"] == 1]["Amount"]
    normal = df[df["Class"] == 0]["Amount"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(normal, bins=50, color="steelblue")
    axes[0].set_title("قيمة المعاملات العادية")
    axes[1].hist(fraud, bins=50, color="crimson")
    axes[1].set_title("قيمة معاملات الاحتيال")
    plt.tight_layout()

    if save:
        os.makedirs(FIGURES_DIR, exist_ok=True)
        plt.savefig(os.path.join(FIGURES_DIR, "amount_distribution.png"), bbox_inches="tight")
    plt.show()


def plot_time_distribution(df: pd.DataFrame, save: bool = True) -> None:
    """
    توزيع المعاملات عبر الزمن (عمود Time) لكل فئة.

    Args:
        df (pd.DataFrame): البيانات، لازم تحتوي على 'Time' و 'Class'.
        save (bool): لو True، يحفظ الرسمة في reports/figures/
    """
    fraud = df[df["Class"] == 1]["Time"]
    normal = df[df["Class"] == 0]["Time"]

    plt.figure(figsize=(12, 5))
    plt.hist(normal, bins=50, alpha=0.6, label="عادي", color="steelblue")
    plt.hist(fraud, bins=50, alpha=0.6, label="احتيال", color="crimson")
    plt.title("توزيع المعاملات عبر الزمن")
    plt.xlabel("Time (بالثواني من أول معاملة)")
    plt.ylabel("العدد")
    plt.legend()
    plt.tight_layout()

    if save:
        os.makedirs(FIGURES_DIR, exist_ok=True)
        plt.savefig(os.path.join(FIGURES_DIR, "time_distribution.png"), bbox_inches="tight")
    plt.show()
