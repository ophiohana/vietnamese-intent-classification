"""Plot ANN-01 vs ANN-07 loss curves and multi-seed validation statistics."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TUNING = ROOT / "results/ann/tuning"
SEED_DIR = ROOT / "results/ann/seed_evaluation"
FIG = ROOT / "results/figures"


def loss_plots(version):
    for exp in ("ANN-01", "ANN-07"):
        # Original tuning curves (seed 42) are intentionally preserved.
        path = TUNING / version / f"{exp}_history.csv"
        df = pd.read_csv(path).sort_values("epoch")
        best = df.loc[df["macro_f1"].idxmax()]
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(df["epoch"], df["train_loss"], label="Training CE")
        ax.plot(df["epoch"], df["dev_loss"], label="Validation CE")
        ax.axvline(best["epoch"], linestyle="--", color="gray", label=f"Best Macro-F1 epoch: {int(best['epoch'])}")
        ax.set(xlabel="Epoch", ylabel="Cross-entropy loss", title=f"{exp} Loss - {version.capitalize()} Train (seed 42)")
        ax.set_ylim(bottom=0)
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIG / f"ann_{exp.lower()}_loss_{version}.png", dpi=300)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    for exp in ("ANN-01", "ANN-07"):
        df = pd.read_csv(TUNING / version / f"{exp}_history.csv").sort_values("epoch")
        best = df.loc[df["macro_f1"].idxmax()]
        line, = ax.plot(df["epoch"], df["dev_loss"], label=f"{exp} validation CE")
        ax.scatter(best["epoch"], best["dev_loss"], color=line.get_color(), marker="o", zorder=3,
                   label=f"{exp} selected epoch {int(best['epoch'])}")
    ax.set(xlabel="Epoch", ylabel="Validation cross-entropy", title=f"Weight Decay: Validation Loss - {version.capitalize()} Train (seed 42)")
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / f"ann_weight_decay_loss_{version}.png", dpi=300)
    plt.close(fig)


def seed_plot():
    df = pd.read_csv(SEED_DIR / "seed_summary.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(2)
    width = 0.34
    for i, version in enumerate(("original", "clean")):
        sub = df[df["train_version"] == version].set_index("experiment").loc[["ANN-01", "ANN-07"]]
        bars = ax.bar(x + (i - .5)*width, sub["macro_f1_mean"], width,
                      yerr=sub["macro_f1_std"], capsize=4, label=version.capitalize())
        ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xticks(x, ["ANN-01 (Baseline)", "ANN-07 (Weight Decay)"])
    ax.set(ylabel="Validation Macro-F1 (mean ± sample SD)", title="ANN Stability Across Three Random Seeds", ylim=(0, 1))
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "ann_seed_stability.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loss-only", action="store_true", help="Plot existing seed-42 histories only.")
    args = parser.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    for version in ("original", "clean"):
        loss_plots(version)
    if not args.loss_only:
        seed_plot()
    print("Figures saved to:", FIG)


if __name__ == "__main__":
    main()
