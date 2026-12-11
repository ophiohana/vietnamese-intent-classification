"""Measure split overlap and score frozen classifiers on non-overlapping Test rows."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.data_loader import load_all_splits
from src.evaluation.evaluate_all import MODELS, ROOT, VERSIONS, load_predictor
from src.evaluation.metrics import calculate_metrics, get_evaluation_labels
from src.preprocess import prepare_splits


DEFAULT_OUTPUT_DIR = ROOT / "results" / "evaluation" / "leakage_audit"
TEXT_COLUMN = "normalized_sentence"


def count_overlap(left, right, text_column):
    """Count exact sentence matches and exact sentence/intent matches."""
    matching_rows = right[text_column].isin(left[text_column])
    left_pairs = pd.MultiIndex.from_frame(left[[text_column, "intent"]])
    right_pairs = pd.MultiIndex.from_frame(right[[text_column, "intent"]])
    return {
        "reference_samples": len(left),
        "comparison_samples": len(right),
        "unique_matching_sentences": right.loc[matching_rows, text_column].nunique(),
        "matching_samples": int(matching_rows.sum()),
        "matching_sentence_and_intent_samples": int(right_pairs.isin(left_pairs).sum()),
    }


def sparse_row_keys(matrix):
    """Represent a sparse row by its feature indices and exact TF-IDF values."""
    matrix = matrix.tocsr().sorted_indices()
    return [
        (matrix.indices[start:end].tobytes(), matrix.data[start:end].tobytes())
        for start, end in zip(matrix.indptr[:-1], matrix.indptr[1:])
    ]


def audit(data_dir=None, output_dir=DEFAULT_OUTPUT_DIR):
    raw = load_all_splits(data_dir=data_dir)
    overlap_rows = []
    artifact_rows = []
    score_rows = []

    for version in VERSIONS:
        splits = prepare_splits(raw, train_version=version)
        train, dev, test = (splits[name] for name in ("train", "dev", "test"))
        train_text, dev_text, test_text = (
            frame[TEXT_COLUMN] for frame in (train, dev, test)
        )
        y_train = train["intent"].to_numpy(dtype=str)
        y_dev = dev["intent"].to_numpy(dtype=str)
        y_test = test["intent"].to_numpy(dtype=str)
        labels = get_evaluation_labels(y_train, y_test)
        dev_labels = get_evaluation_labels(y_train, y_dev)

        for reference, comparison in (("train", "dev"), ("train", "test"), ("dev", "test")):
            for text_column in ("sentence", TEXT_COLUMN):
                overlap_rows.append({
                    "train_version": version,
                    "reference_split": reference,
                    "comparison_split": comparison,
                    "text_column": text_column,
                    **count_overlap(splits[reference], splits[comparison], text_column),
                })

        train_seen = test_text.isin(train_text).to_numpy()
        dev_seen = test_text.isin(dev_text).to_numpy()

        for model in MODELS:
            vectorizer, predict, metadata = load_predictor(ROOT, model, version, y_train)
            rebuilt = clone(vectorizer).set_params(vocabulary=None).fit(train_text)
            X_dev = vectorizer.transform(dev_text)
            X_test = vectorizer.transform(test_text)
            dev_macro_f1 = calculate_metrics(y_dev, predict(X_dev), dev_labels)["macro_f1"]
            test_prediction = predict(X_test)

            train_keys = set(sparse_row_keys(vectorizer.transform(train_text)))
            dev_keys = set(sparse_row_keys(X_dev))
            test_keys = sparse_row_keys(X_test)
            train_vector_seen = np.array([key in train_keys for key in test_keys])
            dev_vector_seen = np.array([key in dev_keys for key in test_keys])
            expected_dev_f1 = metadata.get("dev_macro_f1")
            dev_f1_matches = expected_dev_f1 is not None and bool(
                np.isclose(dev_macro_f1, expected_dev_f1, atol=1e-8, rtol=0)
            )
            artifact_rows.append({
                "model": model,
                "train_version": version,
                "artifact_sha256": metadata["artifact_sha256"],
                "vocabulary_matches_train_only": vectorizer.vocabulary_ == rebuilt.vocabulary_,
                "idf_matches_train_only": np.array_equal(vectorizer.idf_, rebuilt.idf_),
                "dev_macro_f1": dev_macro_f1,
                "dev_macro_f1_matches_artifact": dev_f1_matches,
                "test_rows_with_train_text_match": int(train_seen.sum()),
                "test_rows_with_dev_text_match": int(dev_seen.sum()),
                "test_rows_with_train_or_dev_text_match": int((train_seen | dev_seen).sum()),
                "test_rows_with_train_vector_match": int(train_vector_seen.sum()),
                "test_rows_with_dev_vector_match": int(dev_vector_seen.sum()),
                "test_rows_with_train_or_dev_vector_match": int(
                    (train_vector_seen | dev_vector_seen).sum()
                ),
                "additional_test_rows_with_train_vector_match": int(
                    (train_vector_seen & ~train_seen).sum()
                ),
            })

            subsets = {
                "official": np.ones(len(test), dtype=bool),
                "train_text_overlap": train_seen,
                "no_train_text_overlap": ~train_seen,
                "no_train_or_dev_text_overlap": ~(train_seen | dev_seen),
                "no_train_tfidf_overlap": ~train_vector_seen,
                "no_train_or_dev_tfidf_overlap": ~(train_vector_seen | dev_vector_seen),
            }
            for subset, mask in subsets.items():
                sample_count = int(mask.sum())
                y_true = y_test[mask]
                y_pred = test_prediction[mask]
                metrics = calculate_metrics(y_true, y_pred, labels) if sample_count else {}
                score_rows.append({
                    "model": model,
                    "train_version": version,
                    "subset": subset,
                    "samples": sample_count,
                    "correct": int((y_true == y_pred).sum()),
                    "evaluation_labels": len(labels),
                    **metrics,
                })

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "split_overlap.csv": overlap_rows,
        "artifact_checks.csv": artifact_rows,
        "test_subset_metrics.csv": score_rows,
    }
    for name, rows in outputs.items():
        path = output_dir / name
        pd.DataFrame(rows).to_csv(path, index=False, float_format="%.10f", lineterminator="\n")
        print(f"Wrote {len(rows)} rows to {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    audit(data_dir=args.data_dir, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
