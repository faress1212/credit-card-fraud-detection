"""
Exploratory Data Analysis (EDA) plots for the fraud detection project.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

from src.utils.config import FIGURES_DIR


def plot_class_distribution(df: pd.DataFrame, save: bool = True) -> None:
    """
    Plot the count of normal transactions vs fraud transactions.

    Args:
        df (pd.DataFrame): The data, must contain a 'Class' column.
        save (bool): If True, saves the plot to reports/figures/
    """
    counts = df["Class"].value_counts()
    counts.plot(kind="bar", color=["steelblue", "crimson"])
    plt.title("Class Distribution (0 = Normal, 1 = Fraud)")
    plt.xlabel("Class")
    plt.ylabel("Number")
    plt.tight_layout()

    if save:
        os.makedirs(FIGURES_DIR, exist_ok=True)
        plt.savefig(os.path.join(FIGURES_DIR, "class_distribution.png"), bbox_inches="tight")
    plt.show()


def plot_amount_distribution(df: pd.DataFrame, save: bool = True) -> None:
    """
    Compare the distribution of transaction Amount between normal and fraud transactions.

    Args:
        df (pd.DataFrame): The data, must contain 'Amount' and 'Class'.
        save (bool): If True, saves the plot to reports/figures/
    """
    fraud = df[df["Class"] == 1]["Amount"]
    normal = df[df["Class"] == 0]["Amount"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(normal, bins=50, color="steelblue")
    axes[0].set_title("Normal Transactions")
    axes[1].hist(fraud, bins=50, color="crimson")
    axes[1].set_title("Fraud Transactions")
    plt.tight_layout()

    if save:
        os.makedirs(FIGURES_DIR, exist_ok=True)
        plt.savefig(os.path.join(FIGURES_DIR, "amount_distribution.png"), bbox_inches="tight")
    plt.show()


def plot_time_distribution(df: pd.DataFrame, save: bool = True) -> None:
    """
    Distribution of transactions over time (Time column) for each class.

    Args:
        df (pd.DataFrame): The data, must contain 'Time' and 'Class'.
        save (bool): If True, saves the plot to reports/figures/
    """
    fraud = df[df["Class"] == 1]["Time"]
    normal = df[df["Class"] == 0]["Time"]

    plt.figure(figsize=(12, 5))
    plt.hist(normal, bins=50, alpha=0.6, label="Normal", color="steelblue", edgecolor='black')
    plt.hist(fraud, bins=50, alpha=0.6, label="Fraud", color="crimson")
    plt.title("Transaction Distribution Over Time")
    plt.xlabel("Time (seconds since first transaction)")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()

    if save:
        os.makedirs(FIGURES_DIR, exist_ok=True)
        plt.savefig(os.path.join(FIGURES_DIR, "time_distribution.png"), bbox_inches="tight")
    plt.show()