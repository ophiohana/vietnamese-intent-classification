
"""Load a tuned SVM model and predict Vietnamese intent."""

import argparse

from pathlib import Path

import joblib
import numpy as np

from src.preprocess import normalize_text


ROOT = Path(__file__).resolve().parents[2]


class SVMClassifier:

    def __init__(self, train_version="original"):
        """Load the selected SVM model and fitted vectorizer."""

        if train_version not in ("original", "clean"):

            raise ValueError(
                "train_version must be original or clean."
            )

        model_path = (
            ROOT
            / "artifacts"
            / "svm"
            / f"svm_{train_version}.joblib"
        )

        if not model_path.exists():

            raise FileNotFoundError(
                f"Model artifact not found: {model_path}\n"
                "Run python -m src.models.svm.tune first."
            )

        artifact = joblib.load(model_path)

        self.model = artifact["model"]

        self.vectorizer = artifact["vectorizer"]

        self.train_version = train_version

        if artifact["train_version"] != train_version:

            raise ValueError(
                "Artifact train version does not match."
            )

        num_features = len(
            self.vectorizer.vocabulary_
        )

        if num_features != self.model.n_features_in_:

            raise ValueError(
                "Vectorizer dimension does not match model."
            )

        if num_features != artifact["input_dim"]:

            raise ValueError(
                "Artifact input dimension does not match."
            )

        if (
            self.model.classes_.tolist()
            != artifact["classes"]
        ):

            raise ValueError(
                "Model classes do not match artifact metadata."
            )

        self.metadata = {
            key: value
            for key, value in artifact.items()
            if key not in ("model", "vectorizer")
        }


    def predict(self, sentence, top_k=3):
        """Return the predicted intent and ranked decision scores."""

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

        X = self.vectorizer.transform(
            [sentence]
        )

        if X.nnz == 0:

            raise ValueError(
                "No known features in vocabulary."
            )

        predicted_intent = self.model.predict(X)[0]

        # LinearSVC returns decision scores, not probabilities
        scores = self.model.decision_function(X)

        if len(self.model.classes_) == 2:

            score = float(np.ravel(scores)[0])

            scores = np.array([-score, score])

        else:

            scores = scores[0]

        top_indices = np.argsort(
            -scores,
            kind="stable",
        )[:min(top_k, len(scores))]

        predictions = [
            {
                "intent": str(self.model.classes_[idx]),
                "score": float(scores[idx]),
            }
            for idx in top_indices
        ]

        predicted_index = np.where(
            self.model.classes_ == predicted_intent
        )[0][0]

        return {
            "predicted_intent": str(predicted_intent),
            "score": float(scores[predicted_index]),
            "score_type": "decision_score",
            "top_predictions": predictions,
        }


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--train-version",
        choices=["original", "clean"],
        default="original",
    )

    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Load and verify model artifacts.",
    )

    args = parser.parse_args()

    clf = SVMClassifier(
        train_version=args.train_version
    )

    print("=== SVM INTENT CLASSIFIER ===")

    for key, value in clf.metadata.items():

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

            result = clf.predict(
                sentence,
                top_k=3,
            )

            print(
                "Predicted intent:",
                result["predicted_intent"]
            )

            print("\nTop 3 decision scores:")

            for item in result["top_predictions"]:

                print(
                    item["intent"],
                    f"{item['score']:.4f}"
                )

        except ValueError as exc:

            print("Error:", exc)


if __name__ == "__main__":
    main()
