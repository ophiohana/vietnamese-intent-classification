
import copy
import argparse
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder

from src.feature_extraction import prepare_features
from src.models.ann.model import IntentANN

from src.models.ann.train import (
    set_seed,
    train_one_epoch,
    evaluate
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[3]

RESULT_DIR = ROOT / "results/ann/tuning"
ARTIFACT_DIR = ROOT / "artifacts/ann/tuned"

SEED = 42
BATCH_SIZE = 64
MAX_EPOCHS = 50
PATIENCE = 7

EXPERIMENTS = [
    {
        "id": "ANN-01",
        "hidden_dims": (256, 128),
        "dropout": 0.3,
        "lr": 0.001,
        "weighted": False
    },
    {
        "id": "ANN-02",
        "hidden_dims": (128,),
        "dropout": 0.3,
        "lr": 0.001,
        "weighted": False
    },
    {
        "id": "ANN-03",
        "hidden_dims": (512, 256),
        "dropout": 0.3,
        "lr": 0.001,
        "weighted": False
    },
    {
        "id": "ANN-04",
        "hidden_dims": (256, 128),
        "dropout": 0.5,
        "lr": 0.001,
        "weighted": False
    },
    {
        "id": "ANN-05",
        "hidden_dims": (256, 128),
        "dropout": 0.3,
        "lr": 0.0005,
        "weighted": False
    },
    {
        "id": "ANN-06",
        "hidden_dims": (256, 128),
        "dropout": 0.3,
        "lr": 0.001,
        "weighted": True
    },
    #thêm vào
    {
        "id": "ANN-07",
        "hidden_dims": (256, 128),
        "dropout": 0.3,
        "lr": 0.001,
        "weighted": False,
        "weight_decay": 0.0001
    },
    {
        "id": "ANN-08",
        "hidden_dims": (512, 256),
        "dropout": 0.3,
        "lr": 0.001,
        "weighted": True
    },
    {
        "id": "ANN-09",
        "hidden_dims": (512, 256),
        "dropout": 0.5,
        "lr": 0.001,
        "weighted": False
    },
    {
        "id": "ANN-10",
        "hidden_dims": (512, 256),
        "dropout": 0.3,
        "lr": 0.001,
        "weighted": False,
        "weight_decay": 0.0001
    }
]


# ==========================================
# 2. CLASS WEIGHTS
# ==========================================

def calculate_class_weights(y_train, num_classes):

    counts = np.bincount(
        y_train,
        minlength=num_classes
    )

    weights = np.sqrt(
        len(y_train) / (num_classes * counts)
    )

    # Normalize average class weight to 1
    weights = weights / weights.mean()

    return torch.tensor(
        weights,
        dtype=torch.float32
    )


# ==========================================
# 3. RUN ONE EXPERIMENT
# ==========================================

def run_experiment(features, config, version, device):

    set_seed(SEED)

    encoder = LabelEncoder()

    encoded_labels = encoder.fit_transform(
        features.y_train
    )

    X_train = torch.from_numpy(
        features.X_train.toarray()
    ).float()

    X_dev = torch.from_numpy(
        features.X_dev.toarray()
    ).float()

    y_train = torch.tensor(
        encoded_labels,
        dtype=torch.long
    )

    labels = sorted(
        set(features.y_train) |
        set(features.y_dev)
    )

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED)
    )

    input_dim = X_train.shape[1]
    num_classes = len(encoder.classes_)

    model = IntentANN(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_dims=config["hidden_dims"],
        dropout=config["dropout"]
    ).to(device)

    # Training loss

    if config["weighted"]:

        weights = calculate_class_weights(
            encoded_labels,
            num_classes
        ).to(device)

        train_criterion = nn.CrossEntropyLoss(
            weight=weights
        )

    else:

        train_criterion = nn.CrossEntropyLoss()

    # Keep validation loss unweighted
    dev_criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config.get("weight_decay", 0.0)
    )

    best_f1 = -1.0
    best_epoch = 0
    best_state = None

    no_improvement = 0
    history = []

    start_time = perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):

        train_loss = train_one_epoch(
            model,
            train_loader,
            train_criterion,
            optimizer,
            device
        )

        metrics = evaluate(
            model,
            X_dev,
            features.y_dev,
            encoder,
            dev_criterion,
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
            f"{config['id']} | "
            f"Epoch {epoch:02d} | "
            f"Loss={train_loss:.4f} | "
            f"Dev F1={metrics['macro_f1']:.4f}",
            flush=True
        )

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
            break

    training_time = perf_counter() - start_time

    # Restore best checkpoint

    model.load_state_dict(best_state)

    final_metrics = evaluate(
        model,
        X_dev,
        features.y_dev,
        encoder,
        dev_criterion,
        labels,
        device
    )

    result = {
        "experiment": config["id"],
        "train_version": version,
        "hidden_dims": str(config["hidden_dims"]),
        "dropout": config["dropout"],
        "learning_rate": config["lr"],
        "weight_decay": config.get("weight_decay", 0.0), #thêm
        "weighted_loss": config["weighted"],
        "best_epoch": best_epoch,
        "epochs_trained": len(history),
        "accuracy": final_metrics["accuracy"],
        "macro_f1": final_metrics["macro_f1"],
        "weighted_f1": final_metrics["weighted_f1"],
        "dev_loss": final_metrics["dev_loss"],
        "training_time_seconds": training_time,
        "trainable_parameters": sum(
            p.numel() for p in model.parameters()
            if p.requires_grad
        ),
        "seed": SEED
    }

    checkpoint = {
        "model_state_dict": best_state,
        "input_dim": input_dim,
        "num_classes": num_classes,
        "hidden_dims": list(config["hidden_dims"]),
        "dropout": config["dropout"],
        "classes": encoder.classes_.tolist(),
        "best_epoch": best_epoch,
        "dev_macro_f1": best_f1,
        "train_version": version,
        "seed": SEED,
        "experiment": config["id"],
        "learning_rate": config["lr"],
        "weight_decay": config.get("weight_decay", 0.0),  # THÊM
        "weighted_loss": config["weighted"]
    }

    return result, checkpoint, encoder, history


# ==========================================
# 4. MAIN TUNING PIPELINE
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train-version",
        choices=["original", "clean", "both"],
        default="both"
    )

    args = parser.parse_args()

    versions = (
        ["original", "clean"]
        if args.train_version == "both"
        else [args.train_version]
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    for version in versions:

        print(f"\n=== TRAIN VERSION: {version} ===")

        features = prepare_features(
            train_version=version
        )

        best_result = None

        for config in EXPERIMENTS:

            print("\nExperiment:", config)

            result, checkpoint, encoder, history = (
                run_experiment(
                    features,
                    config,
                    version,
                    device
                )
            )

            all_results.append(result)

            # Save history of each experiment

            history_dir = RESULT_DIR / version

            history_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            pd.DataFrame(history).to_csv(
                history_dir /
                f"{config['id']}_history.csv",
                index=False
            )

            # Save best configuration per train version

            if (
                best_result is None
                or result["macro_f1"] >
                best_result["macro_f1"]
            ):

                best_result = copy.deepcopy(result)

                save_dir = ARTIFACT_DIR / version

                save_dir.mkdir(
                    parents=True,
                    exist_ok=True
                )

                torch.save(
                    checkpoint,
                    save_dir / "model.pt"
                )

                joblib.dump(
                    features.vectorizer,
                    save_dir / "vectorizer.joblib"
                )

                joblib.dump(
                    encoder,
                    save_dir / "label_encoder.joblib"
                )

            print(
                "\nExperiment result:",
                result
            )

        print(
            "\nBest configuration:",
            best_result
        )

    # Export results without losing the other train version

    output_path = RESULT_DIR / "tuning_results.csv"

    df = pd.DataFrame(all_results)

    if output_path.exists():

        previous = pd.read_csv(output_path)

        previous = previous[
            ~previous["train_version"].isin(versions)
        ]

        df = pd.concat(
            [previous, df],
            ignore_index=True
        )

    df.to_csv(output_path, index=False)

    print("\n=== FINAL TUNING RESULTS ===")

    print(
        df.sort_values(
            "macro_f1",
            ascending=False
        ).to_string(index=False)
    )


if __name__ == "__main__":

    main()
