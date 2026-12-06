
from pathlib import Path

import joblib
import numpy as np

from src.preprocess import normalize_text


ROOT = Path(__file__).resolve().parents[2]

artifact = joblib.load(
    ROOT / "artifacts/naive_bayes/nb_original.joblib"
)

model = artifact["model"]
vectorizer = artifact["vectorizer"]

print("=== NAIVE BAYES INTENT CLASSIFIER ===")
print("Train version:", artifact["train_version"])
print("Alpha:", artifact["alpha"])

while True:

    sentence = input("\nNhap cau tieng Viet: ")

    if sentence.lower() == "exit":
        break

    sentence = normalize_text(sentence)

    if not sentence:
        print("Vui long nhap noi dung.")
        continue

    X = vectorizer.transform([sentence])

    if X.nnz == 0:
        print("Khong co dac trung nao trong vocabulary.")
        continue

    prediction = model.predict(X)[0]

    probabilities = model.predict_proba(X)[0]

    top_indices = np.argsort(probabilities)[::-1][:3]

    print("Predicted intent:", prediction)

    print("\nTop 3 model probabilities:")

    for idx in top_indices:

        print(
            model.classes_[idx],
            f"{probabilities[idx]:.2%}"
        )
