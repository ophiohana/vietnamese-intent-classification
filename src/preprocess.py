
import unicodedata
from typing import Dict, Tuple

import pandas as pd


# =====================================================
# 1. CONFIGURATION
# =====================================================

VALID_SPLITS = ("train", "dev", "test")

REQUIRED_COLUMNS = {"sentence", "intent"}

# =====================================================
# 2. TEXT NORMALIZATION
# =====================================================

def normalize_text(text: str) -> str:
    """
    Normalize a Vietnamese sentence.

    Operations:
        1. Unicode NFC normalization.
        2. Lowercase conversion.
        3. Whitespace normalization.

    Args:
        text: Input sentence.

    Returns:
        Normalized sentence.
    """

    if pd.isna(text):
        return ""

    if not isinstance(text, str):
        raise TypeError(
            "Input text must be a string."
        )

    # Unicode normalization
    text = unicodedata.normalize("NFC", text)

    # Convert to lowercase
    text = text.lower()

    # Normalize whitespace
    text = " ".join(text.split())

    return text

# =====================================================
# 3. NORMALIZE DATAFRAME
# =====================================================

def normalize_dataframe(
    df: pd.DataFrame,
    text_column: str = "sentence",
    output_column: str = "normalized_sentence"
) -> pd.DataFrame:
    """
    Normalize sentences in a DataFrame.

    The original sentence column is preserved.

    Args:
        df: Input DataFrame.
        text_column: Column containing raw sentences.
        output_column: Column storing normalized sentences.

    Returns:
        A copied DataFrame with normalized text.
    """

    if text_column not in df.columns:
        raise ValueError(
            f"Column '{text_column}' not found."
        )

    result = df.copy()

    result[output_column] = (
        result[text_column].apply(normalize_text)
    )

    return result

# =====================================================
# 4. CLEAN TRAINING DATA
# =====================================================

def clean_training_data(
    train_df: pd.DataFrame
) -> Tuple[pd.DataFrame, dict]:
    """
    Clean the training dataset.

    Cleaning operations:
        1. Normalize sentences.
        2. Remove missing and empty samples.
        3. Remove duplicate sentences with identical labels.
        4. Remove all samples with conflicting labels.

    Important:
        - Only training data is allowed.
        - Original DataFrame is not modified.
        - Validation and test sets are not affected.

    Returns:
        cleaned_df: Cleaned training DataFrame.
        report: Dictionary containing cleaning statistics.
    """

    # Validate required columns
    missing_columns = REQUIRED_COLUMNS - set(train_df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Prevent accidental cleaning of dev/test
    if "split" in train_df.columns:
        splits = set(
            train_df["split"].dropna().astype(str).unique()
        )

        if splits and splits != {"train"}:
            raise ValueError(
                "clean_training_data() only accepts "
                "training data."
            )

    original_count = len(train_df)

    # Step 1: Normalize sentences
    working_df = normalize_dataframe(train_df)

    # Step 2: Remove missing and empty samples
    valid_mask = (
        working_df["normalized_sentence"].ne("") &
        working_df["intent"].notna() &
        working_df["intent"].astype(str).str.strip().ne("")
    )

    invalid_removed = int((~valid_mask).sum())

    working_df = working_df.loc[valid_mask].copy()

    # Step 3: Detect conflicting labels
    label_counts = (
        working_df.groupby("normalized_sentence")["intent"]
        .nunique()
    )

    conflicting_sentences = label_counts[
        label_counts > 1
    ].index

    conflict_mask = (
        working_df["normalized_sentence"].isin(
            conflicting_sentences
        )
    )

    conflict_samples_removed = int(conflict_mask.sum())

    # Remove all samples belonging to conflicting sentences
    working_df = working_df.loc[
        ~conflict_mask
    ].copy()

    # Step 4: Remove duplicate sentences with identical labels
    before_deduplication = len(working_df)

    working_df = working_df.drop_duplicates(
        subset=["normalized_sentence", "intent"],
        keep="first"
    )

    duplicates_removed = (
        before_deduplication - len(working_df)
    )

    # Reset index
    cleaned_df = working_df.reset_index(drop=True)

    # Cleaning report
    report = {
        "original_samples": original_count,
        "invalid_samples_removed": invalid_removed,
        "duplicate_samples_removed": duplicates_removed,
        "conflicting_sentences": len(conflicting_sentences),
        "conflicting_samples_removed": conflict_samples_removed,
        "clean_samples": len(cleaned_df),
        "original_intent_classes": train_df["intent"].nunique(),
        "clean_intent_classes": cleaned_df["intent"].nunique()
    }

    return cleaned_df, report


# =====================================================
# 5. PREPARE DATASET SPLITS
# =====================================================

def prepare_splits(
    datasets: Dict[str, pd.DataFrame],
    train_version: str = "original"
) -> Dict[str, pd.DataFrame]:
    """
    Prepare train, dev, and test datasets for modeling.

    Args:
        datasets: Dictionary containing train, dev, test.
        train_version: 'original' or 'clean'.

    Returns:
        Dictionary containing processed DataFrames.
    """

    # Validate dataset splits
    missing_splits = set(VALID_SPLITS) - set(datasets.keys())

    if missing_splits:
        raise ValueError(
            f"Missing dataset splits: {missing_splits}"
        )

    if train_version not in ("original", "clean"):
        raise ValueError(
            "train_version must be 'original' or 'clean'."
        )

    # Normalize all splits
    processed = {}

    for split in VALID_SPLITS:

        df = datasets[split]

        missing_columns = REQUIRED_COLUMNS - set(df.columns)

        if missing_columns:
            raise ValueError(
                f"{split}: Missing columns {missing_columns}"
            )

        processed[split] = normalize_dataframe(df)

    # Optionally clean training data
    if train_version == "clean":

        processed["train"], _ = clean_training_data(
            datasets["train"]
        )

    return processed

# =====================================================
# 6. MODULE TEST
# =====================================================

if __name__ == "__main__":

    if __package__:
        from .data_loader import load_all_splits
    else:
        from data_loader import load_all_splits

    # Load original dataset
    datasets = load_all_splits()

    # Test cleaning
    train_clean, report = clean_training_data(
        datasets["train"]
    )

    # Prepare original and clean versions
    original_data = prepare_splits(
        datasets,
        train_version="original"
    )

    clean_data = prepare_splits(
        datasets,
        train_version="clean"
    )

    print("=== PREPROCESSING MODULE TEST ===")

    print("\n--- CLEANING REPORT ---")

    for key, value in report.items():
        print(f"{key}: {value}")

    print("\n--- ORIGINAL DATA ---")

    for split, df in original_data.items():
        print(f"{split}: {len(df)} samples")

    print("\n--- CLEAN DATA ---")

    for split, df in clean_data.items():
        print(f"{split}: {len(df)} samples")
