
import argparse
from pathlib import Path

import joblib
import numpy as np

from src.preprocess import normalize_text


ROOT = Path(__file__).resolve().parents[2]


class NBClassifier:

    def __init__(self, train_version="original"):

        if train_version not in ("original", "clean"):
            raise ValueError(
                "train_version must be original or clean."
            )

        model_path = (
            ROOT / "artifacts" / "naive_bayes"
            / f"nb_{train_version}.joblib"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {model_path}"
            )

        artifact = joblib.load(model_path)

        self.model = artifact["model"]
        self.vectorizer = artifact["vectorizer"]

        self.train_version = train_version

        self.metadata = {
            key: value
            for key, value in artifact.items()
            if key not in ("model", "vectorizer")
        }

        # Verify model and vectorizer

        if artifact["train_version"] != train_version:
            raise ValueError(
                "Artifact train version does not match."
            )

        if (
            len(self.vectorizer.vocabulary_)
            != self.model.n_features_in_
        ):
            raise ValueError(
                "Vectorizer dimension does not match model."
            )

    def predict(self, sentence, top_k=3):

        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError(
                "top_k must be a positive integer."
            )

        if not isinstance(sentence, str):
            raise ValueError(
                "Input sentence must be a string."
            )

        sentence = normalize_text(sentence)

        if not sentence:
            raise ValueError(
                "Input sentence is empty."
            )

        X = self.vectorizer.transform([sentence])

        if X.nnz == 0:
            raise ValueError(
                "No known features in vocabulary."
            )

        probabilities = self.model.predict_proba(X)[0]

        top_indices = np.argsort(
            -probabilities,
            kind="stable"
        )[:min(top_k, len(probabilities))]

        predictions = [
            {
                "intent": str(self.model.classes_[idx]),
                "probability": float(probabilities[idx])
            }
            for idx in top_indices
        ]

        return {
            "predicted_intent": predictions[0]["intent"],
            "probability": predictions[0]["probability"],
            "top_predictions": predictions
        }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train-version",
        choices=["original", "clean"],
        default="original"
    )

    parser.add_argument(
        "--check-only",
        action="store_true"
    )

    args = parser.parse_args()

    classifier = NBClassifier(args.train_version)

    print("=== NAIVE BAYES INTENT CLASSIFIER ===")

    for key, value in classifier.metadata.items():
        print(f"{key}: {value}")

    if args.check_only:
        return

    while True:

        try:
            sentence = input(
                "\nNhap cau tieng Viet (exit de thoat): "
            )

        except (EOFError, KeyboardInterrupt):
            break

        if sentence.strip().lower() == "exit":
            break

        try:

            result = classifier.predict(sentence)

            print(
                "Predicted intent:",
                result["predicted_intent"]
            )

            print("\nTop 3 model probabilities:")

            for item in result["top_predictions"]:

                print(
                    item["intent"],
                    f"{item['probability']:.2%}"
                )

        except ValueError as error:

            print("Error:", error)


if __name__ == "__main__":
    main()
