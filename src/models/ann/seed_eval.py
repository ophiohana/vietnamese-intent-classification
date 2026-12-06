"""Paired multi-seed validation of ANN-01 vs ANN-07; no model files are changed."""
import argparse
from pathlib import Path
import math

import pandas as pd
import torch

from src.feature_extraction import prepare_features
from src.models.ann import tune

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/ann/seed_evaluation"
TUNING_CSV = ROOT / "results/ann/tuning/tuning_results.csv"
SEEDS = (42, 123, 2026)
VERSIONS = ("original", "clean")
IDS = ("ANN-01", "ANN-07")
METRICS = ("accuracy", "macro_f1", "weighted_f1")


def matching_config(row, config):
    """Verify recorded settings before reusing the previous seed-42 run."""
    try:
        return (
            str(row["hidden_dims"]) == str(config["hidden_dims"])
            and math.isclose(float(row["dropout"]), config["dropout"])
            and math.isclose(float(row["learning_rate"]), config["lr"])
            and math.isclose(float(row["weight_decay"]), config.get("weight_decay", 0.0))
            and str(row["weighted_loss"]).lower() == str(config["weighted"]).lower()
            and all(math.isfinite(float(row[m])) and 0 <= float(row[m]) <= 1 for m in METRICS)
        )
    except (KeyError, ValueError, TypeError):
        return False


def cached_seed42(previous, version, config):
    required = {"experiment", "train_version", "seed"}
    if not required.issubset(previous.columns):
        return None
    rows = previous[(previous["experiment"] == config["id"])
                    & (previous["train_version"] == version)
                    & (pd.to_numeric(previous["seed"], errors="coerce") == 42)]
    if len(rows) != 1 or not matching_config(rows.iloc[0], config):
        return None
    return rows.iloc[0].to_dict()


def get_configs():
    configs = {c["id"]: c for c in tune.EXPERIMENTS}
    expected = {
        "ANN-01": (0.0, False),
        "ANN-07": (0.0001, False),
    }
    selected = []
    for exp, (decay, weighted) in expected.items():
        c = configs.get(exp)
        if (c is None or tuple(c["hidden_dims"]) != (256, 128)
                or c["dropout"] != 0.3 or c["lr"] != 0.001
                or c["weighted"] != weighted
                or c.get("weight_decay", 0.0) != decay):
            raise ValueError(f"Unexpected or missing config: {exp}. Check tune.py.")
        selected.append(c)
    return selected


def summarize(df):
    summary = df.groupby(["train_version", "experiment"], sort=False).agg(
        n_seeds=("seed", "nunique"),
        accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        weighted_f1_mean=("weighted_f1", "mean"), weighted_f1_std=("weighted_f1", "std"),
    ).reset_index()
    pairs = df.pivot(index=["train_version", "seed"], columns="experiment", values="macro_f1").reset_index()
    pairs["delta_macro_f1"] = pairs["ANN-07"] - pairs["ANN-01"]
    deltas = pairs.groupby("train_version").agg(
        delta_mean=("delta_macro_f1", "mean"), delta_std=("delta_macro_f1", "std"),
        positive_seeds=("delta_macro_f1", lambda s: int((s > 0).sum())),
        n_seeds=("delta_macro_f1", "count"),
    ).reset_index()
    return summary, pairs, deltas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun-seed42", action="store_true", help="Recompute all 12 runs on the current environment.")
    args = parser.parse_args()
    configs = get_configs()
    if (tune.BATCH_SIZE, tune.MAX_EPOCHS, tune.PATIENCE) != (64, 50, 7):
        raise ValueError("Training settings differ from the prior protocol (64, 50, 7). Check tune.py.")
    previous = pd.read_csv(TUNING_CSV) if TUNING_CSV.exists() and not args.rerun_seed42 else pd.DataFrame()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    print("Device:", device, flush=True)
    rows = []
    old_seed = tune.SEED
    try:
        for version in VERSIONS:
            features = None
            for seed in SEEDS:
                for config in configs:
                    exp = config["id"]
                    row = cached_seed42(previous, version, config) if seed == 42 else None
                    if row is not None:
                        row["source"] = "previous_tuning"
                        print(f"Reuse: {version} {exp} seed={seed}", flush=True)
                    else:
                        if features is None:
                            features = prepare_features(train_version=version)
                        # The current tune.run_experiment reads tune.SEED internally.
                        # Change only the in-memory module variable; restore it at exit.
                        tune.SEED = seed
                        print(f"\nTrain: {version} {exp} seed={seed}", flush=True)
                        row, _, _, history = tune.run_experiment(features, config, version, device)
                        row["source"] = "new_run"
                        if int(row["seed"]) != seed:
                            raise RuntimeError("run_experiment did not use the requested seed.")
                        history_dir = OUT / "history" / version
                        history_dir.mkdir(parents=True, exist_ok=True)
                        pd.DataFrame(history).to_csv(history_dir / f"{exp}_seed{seed}.csv", index=False)
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(OUT / "seed_results_partial.csv", index=False)
    finally:
        tune.SEED = old_seed
    df = pd.DataFrame(rows).sort_values(["train_version", "experiment", "seed"])
    if len(df) != 12 or df.duplicated(["train_version", "experiment", "seed"]).any():
        raise RuntimeError("Expected exactly 12 distinct experiment results.")
    summary, pairs, deltas = summarize(df)
    df.to_csv(OUT / "seed_results.csv", index=False)
    summary.to_csv(OUT / "seed_summary.csv", index=False)
    pairs.to_csv(OUT / "paired_deltas.csv", index=False)
    deltas.to_csv(OUT / "delta_summary.csv", index=False)
    (OUT / "seed_results_partial.csv").unlink(missing_ok=True)
    print("\n=== Mean and sample standard deviation (validation) ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== Paired differences: ANN-07 minus ANN-01 ===")
    print(pairs.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(deltas.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("Results:", OUT)


if __name__ == "__main__":
    main()
