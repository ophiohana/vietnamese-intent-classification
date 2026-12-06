
import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train-version",
        choices=["original", "clean"],
        default="original"
    )

    args = parser.parse_args()

    version = args.train_version

    df = pd.read_csv(
        ROOT
        / "results"
        / "ann"
        / version
        / "training_history.csv"
    )

    figures_dir = ROOT / "results" / "figures"

    figures_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best_epoch = df.loc[
        df["macro_f1"].idxmax(),
        "epoch"
    ]

    # --------------------------------------------
    # Figure 1: Loss curve
    # --------------------------------------------

    plt.figure(figsize=(9, 5))

    plt.plot(
        df["epoch"],
        df["train_loss"],
        label="Training Loss"
    )

    plt.plot(
        df["epoch"],
        df["dev_loss"],
        label="Validation Loss"
    )

    plt.axvline(
        best_epoch,
        linestyle="--",
        label="Best Epoch"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.title(
        f"ANN Loss Curve - {version.capitalize()} Train"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        figures_dir / f"ann_loss_{version}.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------
    # Figure 2: Validation metrics
    # --------------------------------------------

    plt.figure(figsize=(9, 5))

    plt.plot(
        df["epoch"],
        df["accuracy"],
        label="Accuracy"
    )

    plt.plot(
        df["epoch"],
        df["macro_f1"],
        label="Macro-F1"
    )

    plt.plot(
        df["epoch"],
        df["weighted_f1"],
        label="Weighted-F1"
    )

    plt.axvline(
        best_epoch,
        linestyle="--",
        label="Best Epoch"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Score")

    plt.title(
        f"ANN Validation Metrics - {version.capitalize()}"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        figures_dir / f"ann_metrics_{version}.png",
        dpi=300
    )

    plt.close()

    print("Figures saved to:", figures_dir)


if __name__ == "__main__":

    main()
