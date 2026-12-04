"""Shared TF-IDF feature extraction for PhoATIS intent classification."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class FeatureBundle:
    """Matrices, original string labels, and the fitted vectorizer."""

    vectorizer: TfidfVectorizer
    X_train: csr_matrix
    X_dev: csr_matrix
    X_test: csr_matrix
    y_train: np.ndarray
    y_dev: np.ndarray
    y_test: np.ndarray


def create_vectorizer(
    ngram_range: Tuple[int, int] = (1, 2),
    min_df: int = 1,
    max_df: float = 1.0,
    max_features: Optional[int] = 5000,
    sublinear_tf: bool = False,
) -> TfidfVectorizer:
    """Create an unfitted vectorizer for normalized syllable-level text."""
    return TfidfVectorizer(
        analyzer="word",
        token_pattern=r"(?u)\b\w+\b",
        lowercase=False,
        strip_accents=None,
        stop_words=None,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        sublinear_tf=sublinear_tf,
        use_idf=True,
        smooth_idf=True,
        norm="l2",
        dtype=np.float32,
    )


def _get_text_and_labels(df: pd.DataFrame, split: str):
    required = {"normalized_sentence", "intent"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{split}: Missing columns {sorted(missing)}")
    if df.empty:
        raise ValueError(f"{split}: No samples found.")
    if "split" in df.columns and not df["split"].eq(split).fillna(False).all():
        raise ValueError(f"{split}: Contains rows from a different split.")

    for column in ("normalized_sentence", "intent"):
        valid = df[column].map(lambda value: isinstance(value, str) and bool(value.strip()))
        if not valid.all():
            raise ValueError(f"{split}: Invalid values in {column}.")

    return df["normalized_sentence"].tolist(), df["intent"].to_numpy(dtype=str)


def build_features(
    datasets: Dict[str, pd.DataFrame],
    ngram_range: Tuple[int, int] = (1, 2),
    min_df: int = 1,
    max_df: float = 1.0,
    max_features: Optional[int] = 5000,
    sublinear_tf: bool = False,
) -> FeatureBundle:
    """Vectorize prepared splits; learn vocabulary and IDF only on train."""
    missing = {"train", "dev", "test"} - set(datasets)
    if missing:
        raise ValueError(f"Missing dataset splits: {sorted(missing)}")

    train_text, y_train = _get_text_and_labels(datasets["train"], "train")
    dev_text, y_dev = _get_text_and_labels(datasets["dev"], "dev")
    test_text, y_test = _get_text_and_labels(datasets["test"], "test")

    vectorizer = create_vectorizer(
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        sublinear_tf=sublinear_tf,
    )

    X_train = vectorizer.fit_transform(train_text).tocsr()
    X_dev = vectorizer.transform(dev_text).tocsr()
    X_test = vectorizer.transform(test_text).tocsr()

    return FeatureBundle(vectorizer, X_train, X_dev, X_test,
                         y_train, y_dev, y_test)


def prepare_features(
    train_version: str = "original",
    data_dir: Optional[Union[str, Path]] = None,
    ngram_range: Tuple[int, int] = (1, 2),
    min_df: int = 1,
    max_df: float = 1.0,
    max_features: Optional[int] = 5000,
    sublinear_tf: bool = False,
) -> FeatureBundle:
    """Load raw data, prepare splits and build a fresh TF-IDF representation."""
    from src.data_loader import load_all_splits
    from src.preprocess import prepare_splits

    if train_version not in ("original", "clean"):
        raise ValueError("train_version must be 'original' or 'clean'.")

    datasets = load_all_splits(data_dir=data_dir)
    processed = prepare_splits(datasets, train_version=train_version)
    return build_features(
        processed,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        sublinear_tf=sublinear_tf,
    )


def matrix_statistics(X: csr_matrix) -> dict:
    """Report dimensions, sparsity and all-zero rows without densifying."""
    rows, cols = X.shape
    nonzero = int(X.count_nonzero())
    total = rows * cols
    return {
        "shape": (rows, cols),
        "nonzero": nonzero,
        "sparsity_percent": 100.0 * (1.0 - nonzero / total) if total else 0.0,
        "zero_rows": int(np.count_nonzero(X.getnnz(axis=1) == 0)),
        "dtype": str(X.dtype),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect TF-IDF features (no model training).")
    parser.add_argument("--train-version", choices=("original", "clean"), default="original")
    parser.add_argument("--ngram-max", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args()

    features = prepare_features(
        train_version=args.train_version,
        data_dir=args.data_dir,
        ngram_range=(1, args.ngram_max),
    )
    vocab = features.vectorizer.vocabulary_
    print(f"=== TF-IDF: {args.train_version.upper()} TRAIN ===")
    print("N-gram range:", features.vectorizer.ngram_range)
    print("Vocabulary size:", len(vocab))
    print("Training classes:", len(set(features.y_train)))

    for name, X, y in (
        ("train", features.X_train, features.y_train),
        ("dev", features.X_dev, features.y_dev),
        ("test", features.X_test, features.y_test),
    ):
        stats = matrix_statistics(X)
        print(f"\n{name.upper()}: {stats['shape']}")
        print("Labels:", len(y))
        print("Nonzero entries:", stats["nonzero"])
        print(f"Sparsity: {stats['sparsity_percent']:.2f}%")
        print("Zero-vector rows:", stats["zero_rows"])
        print("Dtype:", stats["dtype"])

    print("\nExample features:", features.vectorizer.get_feature_names_out()[:20].tolist())
    print("Contains 'giá vé':", "giá vé" in vocab)
    print("Contains 'ở':", "ở" in vocab)


if __name__ == "__main__":
    main()
