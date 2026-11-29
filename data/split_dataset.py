"""
Recording-Level Dataset Splitting
=================================

Creates train/validation/test splits from the dataset index.

IMPORTANT
---------
The split is performed at the RECORDING level, not the window level.

This prevents data leakage when one recording is later divided into
multiple overlapping windows.

Output:
    data/splits/train.csv
    data/splits/validation.csv
    data/splits/test.csv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from utils.config import CONFIGS


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INDEX_PATH = (
    ROOT
    / "data"
    / "metadata"
    / "dataset_index.csv"
)

SPLITS_DIR = (
    ROOT
    / "data"
    / "splits"
)


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_CONFIG = CONFIGS["dataset"]

TRAIN_RATIO = float(
    DATASET_CONFIG["train_split"]
)

VALIDATION_RATIO = float(
    DATASET_CONFIG["validation_split"]
)

TEST_RATIO = float(
    DATASET_CONFIG["test_split"]
)

SHUFFLE = bool(
    DATASET_CONFIG["shuffle"]
)

RANDOM_SEED = int(
    DATASET_CONFIG["random_seed"]
)


# ============================================================
# VALIDATE CONFIGURATION
# ============================================================

def validate_split_configuration() -> None:
    """
    Validate the train/validation/test configuration.
    """

    total = (
        TRAIN_RATIO
        + VALIDATION_RATIO
        + TEST_RATIO
    )

    if abs(total - 1.0) > 1e-8:
        raise ValueError(
            "Train, validation, and test ratios "
            f"must sum to 1.0. Current sum: {total}"
        )

    if not 0 < TRAIN_RATIO < 1:
        raise ValueError(
            f"Invalid train ratio: {TRAIN_RATIO}"
        )

    if not 0 < VALIDATION_RATIO < 1:
        raise ValueError(
            f"Invalid validation ratio: {VALIDATION_RATIO}"
        )

    if not 0 < TEST_RATIO < 1:
        raise ValueError(
            f"Invalid test ratio: {TEST_RATIO}"
        )


# ============================================================
# LOAD DATASET INDEX
# ============================================================

def load_dataset_index() -> pd.DataFrame:
    """
    Load the recording-level dataset index.
    """

    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            "Dataset index not found.\n"
            f"Expected: {INDEX_PATH}\n\n"
            "Run first:\n"
            "python -m data.dataset_index"
        )

    dataframe = pd.read_csv(INDEX_PATH)

    if dataframe.empty:
        raise RuntimeError(
            "Dataset index is empty."
        )

    required_columns = {
        "recording_id",
        "dataset_group",
        "file_path",
        "label",
        "label_name",
        "original_sample_rate",
        "duration_seconds",
    }

    missing_columns = (
        required_columns
        - set(dataframe.columns)
    )

    if missing_columns:
        raise ValueError(
            "Dataset index is missing required "
            f"columns: {sorted(missing_columns)}"
        )

    return dataframe


# ============================================================
# CREATE SPLITS
# ============================================================

def create_splits(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Create recording-level stratified splits.

    Stratification preserves approximately the same class
    distribution across train, validation, and test sets.
    """

    # --------------------------------------------------------
    # First split:
    #
    # Train = 70%
    # Temporary = 30%
    # --------------------------------------------------------

    train_df, temporary_df = train_test_split(
        dataframe,
        test_size=(
            VALIDATION_RATIO
            + TEST_RATIO
        ),
        random_state=RANDOM_SEED,
        shuffle=SHUFFLE,
        stratify=dataframe["label"],
    )

    # --------------------------------------------------------
    # Second split:
    #
    # Validation = 15%
    # Test = 15%
    #
    # Temporary contains 30%, so each gets 50%
    # of the temporary set.
    # --------------------------------------------------------

    temporary_test_ratio = (
        TEST_RATIO
        / (
            VALIDATION_RATIO
            + TEST_RATIO
        )
    )

    validation_df, test_df = train_test_split(
        temporary_df,
        test_size=temporary_test_ratio,
        random_state=RANDOM_SEED,
        shuffle=SHUFFLE,
        stratify=temporary_df["label"],
    )

    # --------------------------------------------------------
    # Sort each split for reproducibility
    # --------------------------------------------------------

    train_df = (
        train_df
        .sort_values(
            by=[
                "dataset_group",
                "recording_id",
            ]
        )
        .reset_index(drop=True)
    )

    validation_df = (
        validation_df
        .sort_values(
            by=[
                "dataset_group",
                "recording_id",
            ]
        )
        .reset_index(drop=True)
    )

    test_df = (
        test_df
        .sort_values(
            by=[
                "dataset_group",
                "recording_id",
            ]
        )
        .reset_index(drop=True)
    )

    return (
        train_df,
        validation_df,
        test_df,
    )


# ============================================================
# CHECK FOR LEAKAGE
# ============================================================

def verify_no_recording_overlap(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """
    Verify that no recording appears in multiple splits.
    """

    train_ids = set(
        train_df["recording_id"]
    )

    validation_ids = set(
        validation_df["recording_id"]
    )

    test_ids = set(
        test_df["recording_id"]
    )

    train_validation_overlap = (
        train_ids & validation_ids
    )

    train_test_overlap = (
        train_ids & test_ids
    )

    validation_test_overlap = (
        validation_ids & test_ids
    )

    if train_validation_overlap:
        raise RuntimeError(
            "Recording leakage detected between "
            "train and validation."
        )

    if train_test_overlap:
        raise RuntimeError(
            "Recording leakage detected between "
            "train and test."
        )

    if validation_test_overlap:
        raise RuntimeError(
            "Recording leakage detected between "
            "validation and test."
        )

    print(
        "\n[OK] No recording overlap detected."
    )


# ============================================================
# PRINT SPLIT SUMMARY
# ============================================================

def print_split_summary(
    name: str,
    dataframe: pd.DataFrame,
) -> None:
    """
    Print statistics for one split.
    """

    total = len(dataframe)

    normal = int(
        (dataframe["label"] == 0).sum()
    )

    abnormal = int(
        (dataframe["label"] == 1).sum()
    )

    normal_percentage = (
        normal / total * 100
        if total
        else 0
    )

    abnormal_percentage = (
        abnormal / total * 100
        if total
        else 0
    )

    print(
        f"\n{name}"
    )

    print("-" * 50)

    print(
        f"Total recordings : {total}"
    )

    print(
        f"Normal           : "
        f"{normal} "
        f"({normal_percentage:.2f}%)"
    )

    print(
        f"Abnormal         : "
        f"{abnormal} "
        f"({abnormal_percentage:.2f}%)"
    )

    print(
        "\nGroups:"
    )

    group_counts = (
        dataframe["dataset_group"]
        .value_counts()
        .sort_index()
    )

    for group, count in group_counts.items():

        print(
            f"  {group}: {count}"
        )


# ============================================================
# SAVE SPLITS
# ============================================================

def save_splits(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """
    Save split CSV files.
    """

    SPLITS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_path = (
        SPLITS_DIR / "train.csv"
    )

    validation_path = (
        SPLITS_DIR / "validation.csv"
    )

    test_path = (
        SPLITS_DIR / "test.csv"
    )

    train_df.to_csv(
        train_path,
        index=False,
    )

    validation_df.to_csv(
        validation_path,
        index=False,
    )

    test_df.to_csv(
        test_path,
        index=False,
    )

    print(
        "\nSplits saved:"
    )

    print(
        f"  Train      : {train_path}"
    )

    print(
        f"  Validation : {validation_path}"
    )

    print(
        f"  Test       : {test_path}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("Creating Recording-Level Dataset Splits")
    print("=" * 70)

    print(
        f"\nTrain ratio      : {TRAIN_RATIO:.2f}"
    )

    print(
        f"Validation ratio : {VALIDATION_RATIO:.2f}"
    )

    print(
        f"Test ratio       : {TEST_RATIO:.2f}"
    )

    print(
        f"Random seed      : {RANDOM_SEED}"
    )

    validate_split_configuration()

    dataframe = load_dataset_index()

    print(
        f"\nLoaded {len(dataframe)} recordings."
    )

    train_df, validation_df, test_df = (
        create_splits(dataframe)
    )

    verify_no_recording_overlap(
        train_df,
        validation_df,
        test_df,
    )

    print(
        "\n" + "=" * 70
    )
    print(
        "SPLIT SUMMARY"
    )
    print(
        "=" * 70
    )

    print_split_summary(
        "TRAIN",
        train_df,
    )

    print_split_summary(
        "VALIDATION",
        validation_df,
    )

    print_split_summary(
        "TEST",
        test_df,
    )

    save_splits(
        train_df,
        validation_df,
        test_df,
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "Dataset splitting completed successfully."
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()