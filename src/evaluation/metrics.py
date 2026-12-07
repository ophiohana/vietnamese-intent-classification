
"""Shared evaluation metrics for intent classification."""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


def get_evaluation_labels(y_train, y_true):
    """Return the fixed label space for an evaluation split."""
    return sorted(set(y_train) | set(y_true))


def calculate_metrics(y_true, y_pred, labels):
    """Calculate classification metrics using a fixed label space."""

    observed_labels = sorted(set(y_true))

    return {
        "accuracy": accuracy_score(y_true, y_pred),

        "macro_precision": precision_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0,
        ),

        "macro_recall": recall_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0,
        ),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0,
        ),

        "weighted_f1": f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="weighted",
            zero_division=0,
        ),

        "observed_macro_f1": f1_score(
            y_true,
            y_pred,
            labels=observed_labels,
            average="macro",
            zero_division=0,
        ),
    }


def generate_classification_report(y_true, y_pred, labels):
    """Generate a detailed per-class classification report."""

    return classification_report(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
        digits=4,
    )


def generate_confusion_matrix(y_true, y_pred, labels):
    """Generate a confusion matrix using a fixed label order."""

    return confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )


def print_metrics(metrics):
    """Print evaluation metrics in a readable format."""

    for name, value in metrics.items():
        print(f"{name:<22}: {value:.4f}")


if __name__ == "__main__":

    y_train = np.array(["flight", "airfare", "airline"])

    y_true = np.array([
        "flight",
        "airfare",
        "flight",
        "aircraft",
    ])

    y_pred = np.array([
        "flight",
        "flight",
        "flight",
        "airfare",
    ])

    labels = get_evaluation_labels(y_train, y_true)

    metrics = calculate_metrics(y_true, y_pred, labels)

    print("=== METRICS MODULE TEST ===")
    print("Evaluation labels:", labels)

    print_metrics(metrics)

    print("\n=== CLASSIFICATION REPORT ===")

    print(
        generate_classification_report(
            y_true, y_pred, labels
        )
    )

    print("=== CONFUSION MATRIX ===")

    print(
        generate_confusion_matrix(
            y_true, y_pred, labels
        )
    )
