
"""Train baseline Linear SVM models for intent classification."""

import argparse
import warnings

from pathlib import Path
from time import perf_counter

import pandas as pd

from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning

from src.feature_extraction import prepare_features

from src.evaluation.metrics import (
    get_evaluation_labels,
    calculate_metrics,
    generate_classification_report,
    print_metrics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

RESULT_DIR = PROJECT_ROOT / "results" / "svm"

RANDOM_STATE = 42

TRAIN_VERSIONS = ["original", "clean"]


def create_model(C=1.0, class_weight=None):
    """Initialize a Linear SVM classifier."""

    return LinearSVC(
        C=C,
        penalty="l2",
        loss="squared_hinge",
        dual=True,
        class_weight=class_weight,
        random_state=RANDOM_STATE,
        max_iter=20000,
        tol=1e-4,
    )


def run_experiment(features, version, C=1.0, class_weight=None):
    """Train and evaluate one SVM configuration on dev."""

    model = create_model(
        C=C,
        class_weight=class_weight,
    )

    # Train the classifier
    start_time = perf_counter()

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter("always", ConvergenceWarning)

        model.fit(
            features.X_train,
            features.y_train,
        )

    training_time = perf_counter() - start_time

    converged = not any(
        issubclass(item.category, ConvergenceWarning)
        for item in caught
    )

    if not converged:
        print("WARNING: SVM did not converge.")

    # Fixed evaluation label space
    labels = get_evaluation_labels(
        features.y_train,
        features.y_dev,
    )

    # Predictions on training and development sets
    y_train_pred = model.predict(features.X_train)

    y_dev_pred = model.predict(features.X_dev)

    train_metrics = calculate_metrics(
        features.y_train,
        y_train_pred,
        labels,
    )

    dev_metrics = calculate_metrics(
        features.y_dev,
        y_dev_pred,
        labels,
    )

    # Store experiment information
    result = {
        "model": "LinearSVC",
        "train_version": version,
        "C": C,
        "class_weight": (
            "none" if class_weight is None else class_weight
        ),
        "train_samples": len(features.y_train),
        "num_features": features.X_train.shape[1],

        "train_accuracy": train_metrics["accuracy"],
        "train_macro_f1": train_metrics["macro_f1"],

        **dev_metrics,

        "accuracy_gap": (
            train_metrics["accuracy"] -
            dev_metrics["accuracy"]
        ),

        "macro_f1_gap": (
            train_metrics["macro_f1"] -
            dev_metrics["macro_f1"]
        ),

        "training_time_seconds": training_time,
        "n_iter": int(model.n_iter_),
        "converged": converged,
        "seed": RANDOM_STATE,
    }

    return model, result, y_dev_pred


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--train-version",
        choices=["original", "clean", "both"],
        default="both",
    )

    args = parser.parse_args()

    versions = (
        TRAIN_VERSIONS
        if args.train_version == "both"
        else [args.train_version]
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    for version in versions:

        print(f"\n=== SVM BASELINE: {version.upper()} ===")

        features = prepare_features(
            train_version=version
        )

        print("X_train:", features.X_train.shape)
        print("X_dev:", features.X_dev.shape)

        print(
            "Number of classes:",
            len(set(features.y_train))
        )

        model, result, y_pred = run_experiment(
            features=features,
            version=version,
            C=1.0,
            class_weight=None,
        )

        results.append(result)

        labels = get_evaluation_labels(
            features.y_train,
            features.y_dev,
        )

        metrics = calculate_metrics(
            features.y_dev,
            y_pred,
            labels,
        )

        print("\n=== DEVELOPMENT METRICS ===")

        print_metrics(metrics)

        print(
            "\nTraining time:",
            f"{result['training_time_seconds']:.4f} seconds"
        )

        print(
            "Train accuracy:",
            f"{result['train_accuracy']:.4f}"
        )

        print(
            "Accuracy gap:",
            f"{result['accuracy_gap']:.4f}"
        )

        report = generate_classification_report(
            features.y_dev,
            y_pred,
            labels,
        )

        print("\n=== CLASSIFICATION REPORT ===")
        print(report)

        version_dir = RESULT_DIR / "baseline" / version

        version_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        (version_dir / "classification_report.txt").write_text(
            report,
            encoding="utf-8",
        )

    output_path = RESULT_DIR / "baseline_results.csv"

    results_df = pd.DataFrame(results)

    # Preserve results for train versions not rerun
    if output_path.exists():

        previous = pd.read_csv(output_path)

        previous = previous[
            ~previous["train_version"].isin(versions)
        ]

        results_df = pd.concat(
            [previous, results_df],
            ignore_index=True,
        )

    results_df.to_csv(
        output_path,
        index=False,
    )

    print("\n=== BASELINE RESULTS ===")

    print(
        results_df.to_string(index=False)
    )

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
