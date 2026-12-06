
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd

from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score

from src.feature_extraction import prepare_features


PROJECT_ROOT = Path(__file__).resolve().parents[3]

RESULT_DIR = PROJECT_ROOT / "results" / "naive_bayes"
MODEL_DIR = PROJECT_ROOT / "artifacts" / "naive_bayes"

ALPHA_VALUES = [0.01, 0.1, 0.5, 1.0, 2.0]

TRAIN_VERSIONS = ["original", "clean"]


def main():

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for version in TRAIN_VERSIONS:

        print(f"\n=== TRAIN VERSION: {version} ===")

        features = prepare_features(
            train_version=version
        )

        labels = sorted(
            set(features.y_train) | set(features.y_dev)
        )

        best_model = None
        best_f1 = -1.0
        best_alpha = None

        for alpha in ALPHA_VALUES:

            model = MultinomialNB(
                alpha=alpha,
                fit_prior=True
            )

            start_time = perf_counter()

            model.fit(
                features.X_train,
                features.y_train
            )

            training_time = perf_counter() - start_time

            y_pred = model.predict(features.X_dev)

            accuracy = accuracy_score(
                features.y_dev,
                y_pred
            )

            macro_f1 = f1_score(
                features.y_dev,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0
            )

            weighted_f1 = f1_score(
                features.y_dev,
                y_pred,
                labels=labels,
                average="weighted",
                zero_division=0
            )

            results.append({
                "model": "MultinomialNB",
                "train_version": version,
                "alpha": alpha,
                "train_samples": len(features.y_train),
                "num_features": features.X_train.shape[1],
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "weighted_f1": weighted_f1,
                "training_time_seconds": training_time
            })

            print(
                f"Alpha={alpha:<5} | "
                f"Accuracy={accuracy:.4f} | "
                f"Macro-F1={macro_f1:.4f} | "
                f"Weighted-F1={weighted_f1:.4f}"
            )

            # Select model using dev Macro-F1
            if macro_f1 > best_f1:

                best_f1 = macro_f1
                best_alpha = alpha
                best_model = model

        # Save the best model for each train version

        joblib.dump(
            {
                "model": best_model,
                "vectorizer": features.vectorizer,
                "train_version": version,
                "alpha": best_alpha,
                "dev_macro_f1": best_f1
            },
            MODEL_DIR / f"nb_{version}.joblib"
        )

        print(
            f"\nBest configuration: "
            f"alpha={best_alpha}, "
            f"Macro-F1={best_f1:.4f}"
        )

    # Export experiment results

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULT_DIR / "tuning_results.csv",
        index=False
    )

    print("\n=== EXPERIMENT RESULTS ===")

    print(
        results_df.sort_values(
            "macro_f1",
            ascending=False
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()
