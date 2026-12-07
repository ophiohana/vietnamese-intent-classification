
"""Tune Linear SVM and save the best model per train version."""

import argparse

from pathlib import Path

import joblib
import pandas as pd
import sklearn

from src.feature_extraction import prepare_features

from src.models.svm.train import (
    run_experiment,
    RANDOM_STATE,
    TRAIN_VERSIONS,
)

from src.evaluation.metrics import (
    get_evaluation_labels,
    generate_classification_report,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

RESULT_DIR = PROJECT_ROOT / "results" / "svm"

MODEL_DIR = PROJECT_ROOT / "artifacts" / "svm"

C_VALUES = [
    0.01,
    0.1,
    0.5,
    1.0,
    2.0,
    5.0,
    10.0,
    100.0,
]

CLASS_WEIGHTS = [
    None,
    "balanced",
]


def save_results(results, filename, versions):
    """Save experiment results while preserving other versions."""

    output_path = RESULT_DIR / filename

    df = pd.DataFrame(results)

    if output_path.exists():

        previous = pd.read_csv(output_path)

        previous = previous[
            ~previous["train_version"].isin(versions)
        ]

        df = pd.concat(
            [previous, df],
            ignore_index=True,
        )

    df.to_csv(
        output_path,
        index=False,
    )

    return df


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

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_results = []

    best_results = []

    for version in versions:

        print(f"\n=== SVM TUNING: {version.upper()} ===")

        # Reuse the same feature matrix across configurations
        features = prepare_features(
            train_version=version
        )

        best_model = None

        best_result = None

        best_predictions = None

        best_key = None

        experiment_id = 0

        for C in C_VALUES:

            for class_weight in CLASS_WEIGHTS:

                experiment_id += 1

                model, result, y_pred = run_experiment(
                    features=features,
                    version=version,
                    C=C,
                    class_weight=class_weight,
                )

                result["experiment"] = (
                    f"SVM-{experiment_id:02d}"
                )

                all_results.append(result)

                print(
                    f"{result['experiment']} | "
                    f"C={C:<6} | "
                    f"Weight={str(class_weight):<8} | "
                    f"Accuracy={result['accuracy']:.4f} | "
                    f"Macro-F1={result['macro_f1']:.4f} | "
                    f"Weighted-F1={result['weighted_f1']:.4f} | "
                    f"Converged={result['converged']}"
                )

                # Exclude configurations that did not converge
                if not result["converged"]:
                    continue

                # Select by dev Macro-F1, then accuracy,
                # then stronger regularization (smaller C)
                current_key = (
                    result["macro_f1"],
                    result["accuracy"],
                    -C,
                )

                if (
                    best_key is None
                    or current_key > best_key
                ):

                    best_key = current_key

                    best_model = model

                    best_result = result.copy()

                    best_predictions = y_pred.copy()

        if best_model is None:

            raise RuntimeError(
                f"No converged SVM model for {version}."
            )

        best_results.append(best_result)

        # Save the selected model and its fitted vectorizer
        artifact = {
            "model": best_model,
            "vectorizer": features.vectorizer,
            "train_version": version,
            "model_name": "LinearSVC",
            "C": best_model.C,
            "class_weight": best_model.class_weight,
            "experiment": best_result["experiment"],
            "input_dim": features.X_train.shape[1],
            "classes": best_model.classes_.tolist(),
            "dev_macro_f1": best_result["macro_f1"],
            "dev_accuracy": best_result["accuracy"],
            "random_state": RANDOM_STATE,
            "sklearn_version": sklearn.__version__,
        }

        model_path = (
            MODEL_DIR / f"svm_{version}.joblib"
        )

        joblib.dump(
            artifact,
            model_path,
        )

        # Save the best development classification report
        labels = get_evaluation_labels(
            features.y_train,
            features.y_dev,
        )

        report = generate_classification_report(
            features.y_dev,
            best_predictions,
            labels,
        )

        version_dir = RESULT_DIR / "tuned" / version

        version_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        (version_dir / "classification_report.txt").write_text(
            report,
            encoding="utf-8",
        )

        print("\n=== BEST CONFIGURATION ===")

        for key, value in best_result.items():
            print(f"{key}: {value}")

        print("\nModel saved to:", model_path)

    # Export all experiment results
    save_results(
        all_results,
        "tuning_results.csv",
        versions,
    )

    best_df = save_results(
        best_results,
        "best_results.csv",
        versions,
    )

    print("\n=== BEST SVM MODELS ===")

    print(
        best_df[
            [
                "train_version",
                "experiment",
                "C",
                "class_weight",
                "accuracy",
                "macro_f1",
                "weighted_f1",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
