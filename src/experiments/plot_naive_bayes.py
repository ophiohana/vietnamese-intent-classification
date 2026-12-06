
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]

df = pd.read_csv(
    ROOT / "results/naive_bayes/tuning_results.csv"
)

figures_dir = ROOT / "results/figures"
figures_dir.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(9, 5))

for version in ["original", "clean"]:

    subset = df[
        df["train_version"] == version
    ].sort_values("alpha")

    plt.plot(
        subset["alpha"],
        subset["macro_f1"],
        marker="o",
        label=version.capitalize() + " train"
    )

plt.xscale("log")
plt.xlabel("Alpha")
plt.ylabel("Validation Macro-F1")
plt.title("Effect of Alpha on Multinomial Naive Bayes")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    figures_dir / "nb_alpha_comparison.png",
    dpi=300
)

plt.show()
