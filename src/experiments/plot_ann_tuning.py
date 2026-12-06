
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]

df = pd.read_csv(
    ROOT / "results/ann/tuning/tuning_results.csv"
)

figures_dir = ROOT / "results/figures"

figures_dir.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 1. MACRO-F1 COMPARISON
# ==========================================

pivot = df.pivot(
    index="experiment",
    columns="train_version",
    values="macro_f1"
)

ax = pivot.plot(
    kind="bar",
    figsize=(11, 6),
    width=0.75,
    rot=0
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.3f",
        padding=3,
        fontsize=9
    )

ax.set_title("ANN Hyperparameter Tuning")
ax.set_xlabel("Experiment")
ax.set_ylabel("Validation Macro-F1")
ax.set_ylim(0, 1)

ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    figures_dir / "ann_tuning_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 2. CLASS WEIGHTING EXPERIMENT
# ==========================================

subset = df[
    df["experiment"].isin(["ANN-01", "ANN-06"])
]

pivot = subset.pivot(
    index="experiment",
    columns="train_version",
    values="macro_f1"
)

ax = pivot.plot(
    kind="bar",
    figsize=(8, 5),
    rot=0
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.3f",
        padding=3
    )

ax.set_title("Effect of Class Weighting on ANN")
ax.set_ylabel("Validation Macro-F1")

ax.set_xticklabels([
    "Standard CE",
    "Weighted CE"
])

ax.set_ylim(0, 1)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    figures_dir / "ann_class_weighting.png",
    dpi=300
)

plt.close()

print("Figures saved successfully.")
