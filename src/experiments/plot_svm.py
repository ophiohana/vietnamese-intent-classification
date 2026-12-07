
"""Visualize SVM hyperparameter tuning results."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

RESULT_FILE = (
    ROOT / "results" / "svm" / "tuning_results.csv"
)

FIGURE_DIR = ROOT / "results" / "figures"


def plot_tuning_results(df):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5),
        sharey=True,
    )

    for ax, version in zip(
        axes,
        ["original", "clean"]
    ):

        subset = df[
            df["train_version"] == version
        ]

        for weight in ["none", "balanced"]:

            data = subset[
                (subset["class_weight"] == weight)
                & (subset["converged"] == True)
            ].sort_values("C")

            ax.plot(
                data["C"],
                data["macro_f1"],
                marker="o",
                linewidth=2,
                label=weight,
            )

        ax.set_xscale("log")

        ax.set_title(
            f"{version.capitalize()} Training Data"
        )

        ax.set_xlabel("Regularization Parameter C")

        ax.set_ylabel("Development Macro-F1")

        ax.grid(
            True,
            alpha=0.3,
        )

        ax.legend(
            title="Class Weight"
        )

    fig.suptitle(
        "Linear SVM Hyperparameter Tuning"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "svm_tuning_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_best_results():

    df = pd.read_csv(
        ROOT / "results" / "svm" / "best_results.csv"
    )

    data = df.set_index("train_version")[
        [
            "accuracy",
            "macro_f1",
            "weighted_f1",
        ]
    ]

    ax = data.T.plot(
        kind="bar",
        figsize=(9, 6),
        width=0.65,
    )

    ax.set_title(
        "Best SVM: Original vs Clean Training Data"
    )

    ax.set_ylabel("Score")

    ax.set_ylim(0, 1.1)

    ax.set_xticklabels(
        ["Accuracy", "Macro-F1", "Weighted-F1"],
        rotation=0,
    )

    ax.legend(
        title="Training Data"
    )

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.3f",
            padding=3,
        )

    fig = ax.get_figure()

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "svm_original_clean.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(RESULT_FILE)

    plot_tuning_results(df)

    plot_best_results()

    print("SVM figures saved to:", FIGURE_DIR)


if __name__ == "__main__":
    main()
