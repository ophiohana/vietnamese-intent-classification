
import numpy as np

from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from src.feature_extraction import prepare_features


def main():

    # =========================================
    # 1. FEATURE EXTRACTION
    # =========================================

    features = prepare_features(
        train_version="original"
    )

    X_train = features.X_train
    y_train = features.y_train

    X_dev = features.X_dev
    y_dev = features.y_dev

    print("=== DATASET INFORMATION ===")
    print("X_train:", X_train.shape)
    print("X_dev:", X_dev.shape)
    print("Number of classes:", len(np.unique(y_train)))

    # =========================================
    # 2. INITIALIZE MODEL
    # =========================================

    model = MultinomialNB(
        alpha=1.0,
        fit_prior=True
    )

    # =========================================
    # 3. TRAIN MODEL
    # =========================================

    model.fit(X_train, y_train)

    # =========================================
    # 4. PREDICT ON DEV SET
    # =========================================

    y_pred = model.predict(X_dev)

    # Fixed evaluation label space
    labels = sorted(set(y_train) | set(y_dev))

    # =========================================
    # 5. EVALUATION
    # =========================================

    accuracy = accuracy_score(y_dev, y_pred)

    macro_f1 = f1_score(
        y_dev,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_dev,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0
    )

    print("\n=== NAIVE BAYES BASELINE ===")
    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Macro-F1:    {macro_f1:.4f}")
    print(f"Weighted-F1: {weighted_f1:.4f}")

    print("\n=== CLASSIFICATION REPORT ===")

    print(
        classification_report(
            y_dev,
            y_pred,
            labels=labels,
            zero_division=0
        )
    )


if __name__ == "__main__":
    main()
