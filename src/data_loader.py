
from pathlib import Path
from typing import Optional, Union, Dict

import pandas as pd


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Default PhoATIS dataset directory
DEFAULT_DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "PhoATIS"
    / "syllable-level"
)
# Available dataset splits
VALID_SPLITS = ("train", "dev", "test")

# =====================================================
# 2. READ DATA FILE
# =====================================================

def read_lines(file_path: Path) -> list:
    """
    Read a UTF-8 text file and return its lines.

    Args:
        file_path: Path to the text file.

    Returns:
        List of text lines.
    """

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )

    return file_path.read_text(
        encoding="utf-8"
    ).splitlines()


# =====================================================
# 3. DATA VALIDATION
# =====================================================

def validate_split(df: pd.DataFrame, split: str) -> None:
    """
    Validate the structure and content of a dataset split.

    Checks:
        - Required columns exist.
        - Sentence values are not missing or empty.
        - Intent labels are not missing or empty.

    Note:
        This function does not remove duplicate samples
        or modify the original labels.
    """

    required_columns = {"sentence", "intent", "split"}

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{split}: Missing columns {missing_columns}"
        )

    # Check missing values
    missing_sentences = df["sentence"].isna()
    missing_intents = df["intent"].isna()

    if missing_sentences.any() or missing_intents.any():
        raise ValueError(
            f"{split}: Missing sentence or intent values."
        )

    # Check empty sentences
    empty_sentences = (
        df["sentence"].astype(str).str.strip() == ""
    )

    # Check empty intent labels
    empty_intents = (
        df["intent"].astype(str).str.strip() == ""
    )

    if empty_sentences.any():
        raise ValueError(
            f"{split}: Found empty sentences at rows "
            f"{df.index[empty_sentences].tolist()[:10]}"
        )

    if empty_intents.any():
        raise ValueError(
            f"{split}: Found empty intent labels at rows "
            f"{df.index[empty_intents].tolist()[:10]}"
        )


# =====================================================
# 4. LOAD A SINGLE DATASET SPLIT
# =====================================================

def load_split(
    split: str,
    data_dir: Optional[Union[str, Path]] = None,
    validate: bool = True
) -> pd.DataFrame:
    """
    Load one dataset split: train, dev, or test.

    Args:
        split: Dataset split name.
        data_dir: Directory containing train, dev, test.
        validate: Whether to validate the loaded data.

    Returns:
        DataFrame containing sentence, intent, split.
    """

    if split not in VALID_SPLITS:
        raise ValueError(
            f"Invalid split: {split}. "
            f"Expected one of {VALID_SPLITS}"
        )

    # Use default directory if none is provided
    if data_dir is None:
        data_dir = DEFAULT_DATA_DIR

    data_dir = Path(data_dir)

    split_dir = data_dir / split

    # Read input sentences and intent labels
    sentences = read_lines(split_dir / "seq.in")
    labels = read_lines(split_dir / "label")

    # Check sentence-label alignment
    if len(sentences) != len(labels):
        raise ValueError(
            f"{split}: Number of sentences "
            f"({len(sentences)}) does not match "
            f"number of labels ({len(labels)})."
        )

    # Construct DataFrame
    df = pd.DataFrame({
        "sentence": sentences,
        "intent": labels,
        "split": split
    })

    # Validate dataset
    if validate:
        validate_split(df, split)

    return df


# =====================================================
# 5. LOAD ALL DATASET SPLITS
# =====================================================

def load_all_splits(
    data_dir: Optional[Union[str, Path]] = None,
    validate: bool = True
) -> Dict[str, pd.DataFrame]:
    """
    Load train, dev, and test datasets.

    Returns:
        Dictionary containing three DataFrames:
        train, dev, and test.
    """

    datasets = {}

    for split in VALID_SPLITS:
        datasets[split] = load_split(
            split=split,
            data_dir=data_dir,
            validate=validate
        )

    return datasets


# =====================================================
# 6. MODULE TEST
# =====================================================

if __name__ == "__main__":

    datasets = load_all_splits()

    print("=== DATASET LOADING SUCCESSFUL ===")

    for split, df in datasets.items():

        print(f"\n{split.upper()} SET")

        print("Samples:", len(df))
        print("Intent labels:", df["intent"].nunique())

        print("First sample:")
        print("Sentence:", df.iloc[0]["sentence"])
        print("Intent:", df.iloc[0]["intent"])
