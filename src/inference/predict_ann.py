"""Load the selected ANN checkpoint and predict Vietnamese intent."""
import argparse
from pathlib import Path

import joblib
import torch

from src.models.ann.model import IntentANN
from src.preprocess import normalize_text

ROOT = Path(__file__).resolve().parents[2]


class ANNClassifier:
    def __init__(self, train_version="original"):
        if train_version not in ("original", "clean"):
            raise ValueError("train_version must be original or clean.")
        directory = ROOT / "artifacts/ann/tuned" / train_version
        checkpoint = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
        self.vectorizer = joblib.load(directory / "vectorizer.joblib")
        self.encoder = joblib.load(directory / "label_encoder.joblib")
        if checkpoint["train_version"] != train_version:
            raise ValueError("Checkpoint train version does not match directory.")
        if len(self.vectorizer.vocabulary_) != checkpoint["input_dim"]:
            raise ValueError("Vectorizer dimension does not match checkpoint.")
        if (self.encoder.classes_.tolist() != checkpoint["classes"]
                or len(self.encoder.classes_) != checkpoint["num_classes"]):
            raise ValueError("Label encoder does not match checkpoint.")
        self.model = IntentANN(input_dim=checkpoint["input_dim"],
                               num_classes=checkpoint["num_classes"],
                               hidden_dims=checkpoint["hidden_dims"], dropout=checkpoint["dropout"])
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.metadata = {k: v for k, v in checkpoint.items() if k != "model_state_dict"}

    def predict(self, sentence, top_k=3):
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        sentence = normalize_text(sentence)
        if not sentence:
            raise ValueError("Input sentence is empty.")
        X = self.vectorizer.transform([sentence])
        if X.nnz == 0:
            raise ValueError("No known features in vocabulary.")
        with torch.inference_mode():
            logits = self.model(torch.from_numpy(X.toarray()).float())
            probs = torch.softmax(logits, dim=1)[0]
            top_probs, top_ids = torch.topk(probs, k=min(top_k, probs.numel()))
        labels = self.encoder.inverse_transform(top_ids.numpy())
        predictions = [{"intent": str(label), "probability": float(prob)} for label, prob in zip(labels, top_probs)]
        return {"predicted_intent": predictions[0]["intent"], "probability": predictions[0]["probability"], "top_predictions": predictions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-version", choices=["original", "clean"], default="original")
    parser.add_argument("--check-only", action="store_true", help="Load and verify artifacts without interactive inference.")
    args = parser.parse_args()
    clf = ANNClassifier(args.train_version)
    print("=== ANN CHECKPOINT ===")
    for key, value in clf.metadata.items():
        print(f"{key}: {value}")
    if clf.metadata.get("experiment") != "ANN-07":
        print("WARNING: checkpoint is not ANN-07; verify your tuning outputs.")
    if args.check_only:
        return
    while True:
        try:
            sentence = input("\nNhap cau tieng Viet (exit de thoat): ")
        except (EOFError, KeyboardInterrupt):
            break
        if sentence.strip().lower() == "exit":
            break
        try:
            result = clf.predict(sentence)
            print("Predicted intent:", result["predicted_intent"])
            for item in result["top_predictions"]:
                print(item["intent"], f"{item['probability']:.2%}")
        except ValueError as exc:
            print("Error:", exc)


if __name__ == "__main__":
    main()
