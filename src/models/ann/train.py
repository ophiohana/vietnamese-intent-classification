
import argparse
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from src.feature_extraction import prepare_features
from src.models.ann.model import IntentANN


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[3]

SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 0.001
MAX_EPOCHS = 50
PATIENCE = 7

HIDDEN_DIMS = (256, 128)
DROPOUT = 0.3


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==================================================
# 2. TRAIN ONE EPOCH
# ==================================================

def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device
):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        # Forward propagation
        logits = model(X_batch)

        # Calculate loss
        loss = criterion(logits, y_batch)

        # Backpropagation
        loss.backward()

        # Update model parameters
        optimizer.step()

        batch_size = y_batch.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


# ==================================================
# 3. VALIDATION
# ==================================================

def evaluate(
    model,
    X_dev,
    y_dev,
    encoder,
    criterion,
    labels,
    device
):

    model.eval()

    with torch.no_grad():

        logits = model(X_dev.to(device))

        # Predict all validation samples
        pred_ids = logits.argmax(dim=1).cpu().numpy()

        y_pred = encoder.inverse_transform(pred_ids)

        # Calculate loss only for known labels
        known_mask = np.isin(
            y_dev,
            encoder.classes_
        )

        known_indices = torch.tensor(
            np.flatnonzero(known_mask),
            dtype=torch.long,
            device=device
        )

        if known_mask.any():

            known_targets = torch.tensor(
                encoder.transform(y_dev[known_mask]),
                dtype=torch.long,
                device=device
            )

            dev_loss = criterion(
                logits[known_indices],
                known_targets
            ).item()

        else:

            dev_loss = float("nan")

    return {
        "dev_loss": dev_loss,

        "accuracy": accuracy_score(
            y_dev,
            y_pred
        ),

        "macro_f1": f1_score(
            y_dev,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "weighted_f1": f1_score(
            y_dev,
            y_pred,
            labels=labels,
            average="weighted",
            zero_division=0
        ),

        "predictions": y_pred
    }


# ==================================================
# 4. MAIN TRAINING PIPELINE
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train-version",
        choices=["original", "clean"],
        default="original"
    )

    args = parser.parse_args()

    train_version = args.train_version

    set_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Train version:", train_version)

    # ------------------------------------------------
    # Load TF-IDF features
    # ------------------------------------------------

    features = prepare_features(
        train_version=train_version
    )

    # Convert sparse matrices into dense tensors

    X_train = torch.from_numpy(
        features.X_train.toarray()
    ).float()

    X_dev = torch.from_numpy(
        features.X_dev.toarray()
    ).float()

    # Encode training labels only

    encoder = LabelEncoder()

    y_train = torch.tensor(
        encoder.fit_transform(features.y_train),
        dtype=torch.long
    )

    input_dim = X_train.shape[1]
    num_classes = len(encoder.classes_)

    # Same evaluation label convention as NB

    labels = sorted(
        set(features.y_train) |
        set(features.y_dev)
    )

    unseen_dev = set(features.y_dev) - set(
        encoder.classes_
    )

    print("\n=== DATASET INFORMATION ===")
    print("Train shape:", X_train.shape)
    print("Dev shape:", X_dev.shape)
    print("Input dimension:", input_dim)
    print("Number of classes:", num_classes)
    print("Unseen dev labels:", sorted(unseen_dev))

    # ------------------------------------------------
    # Create DataLoader
    # ------------------------------------------------

    train_dataset = TensorDataset(
        X_train,
        y_train
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED)
    )

    # ------------------------------------------------
    # Initialize ANN
    # ------------------------------------------------

    model = IntentANN(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_dims=HIDDEN_DIMS,
        dropout=DROPOUT
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    total_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\n=== MODEL ARCHITECTURE ===")
    print(model)
    print("Trainable parameters:", total_params)

    # ------------------------------------------------
    # Training and early stopping
    # ------------------------------------------------

    best_f1 = -1.0
    best_epoch = 0
    best_state = None

    no_improvement = 0

    history = []

    for epoch in range(1, MAX_EPOCHS + 1):

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        metrics = evaluate(
            model,
            X_dev,
            features.y_dev,
            encoder,
            criterion,
            labels,
            device
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "dev_loss": metrics["dev_loss"],
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"]
        })

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Dev Loss: {metrics['dev_loss']:.4f} | "
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"Macro-F1: {metrics['macro_f1']:.4f}"
        )

        # Select best checkpoint using dev Macro-F1

        if metrics["macro_f1"] > best_f1:

            best_f1 = metrics["macro_f1"]
            best_epoch = epoch

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            no_improvement = 0

        else:

            no_improvement += 1

        if no_improvement >= PATIENCE:

            print(
                f"\nEarly stopping at epoch {epoch}"
            )

            break

    # ------------------------------------------------
    # Restore best model
    # ------------------------------------------------

    model.load_state_dict(best_state)

    final_metrics = evaluate(
        model,
        X_dev,
        features.y_dev,
        encoder,
        criterion,
        labels,
        device
    )

    print("\n=== BEST ANN MODEL ===")
    print("Best epoch:", best_epoch)

    print(
        f"Accuracy: "
        f"{final_metrics['accuracy']:.4f}"
    )

    print(
        f"Macro-F1: "
        f"{final_metrics['macro_f1']:.4f}"
    )

    print(
        f"Weighted-F1: "
        f"{final_metrics['weighted_f1']:.4f}"
    )

    print("\n=== CLASSIFICATION REPORT ===")

    report = classification_report(
        features.y_dev,
        final_metrics["predictions"],
        labels=labels,
        zero_division=0
    )

    print(report)

    # ------------------------------------------------
    # Save model artifacts and results
    # ------------------------------------------------

    artifact_dir = (
        ROOT / "artifacts" / "ann" / train_version
    )

    result_dir = (
        ROOT / "results" / "ann" / train_version
    )

    artifact_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    result_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        {
            "model_state_dict": best_state,
            "input_dim": input_dim,
            "num_classes": num_classes,
            "hidden_dims": list(HIDDEN_DIMS),
            "dropout": DROPOUT,
            "classes": encoder.classes_.tolist(),
            "best_epoch": best_epoch,
            "dev_macro_f1": best_f1,
            "train_version": train_version,
            "seed": SEED
        },
        artifact_dir / "model.pt"
    )

    joblib.dump(
        features.vectorizer,
        artifact_dir / "vectorizer.joblib"
    )

    joblib.dump(
        encoder,
        artifact_dir / "label_encoder.joblib"
    )

    pd.DataFrame(history).to_csv(
        result_dir / "training_history.csv",
        index=False
    )

    pd.DataFrame([{
        "model": "ANN",
        "train_version": train_version,
        "best_epoch": best_epoch,
        "accuracy": final_metrics["accuracy"],
        "macro_f1": final_metrics["macro_f1"],
        "weighted_f1": final_metrics["weighted_f1"],
        "trainable_parameters": total_params
    }]).to_csv(
        result_dir / "evaluation.csv",
        index=False
    )

    (result_dir / "classification_report.txt").write_text(
        report,
        encoding="utf-8"
    )

    print("\nModel saved to:", artifact_dir)
    print("Results saved to:", result_dir)


if __name__ == "__main__":

    main()
