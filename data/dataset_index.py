"""
Dataset Indexing
================

Builds a metadata index for the PhysioNet/CinC 2016 heart sound dataset.

The raw dataset is expected to have the structure:

data/raw/
    training-a/
        REFERENCE.csv
        a0001.wav
        a0001.hea
        a0001.dat
        ...
    training-b/
        REFERENCE.csv
        ...
    ...

REFERENCE.csv format:

recording,label

Example:

a0001,1
a0002,-1

The original PhysioNet 2016 reference uses:

   -1  -> Normal
    1  -> Abnormal

The index generated here preserves that mapping as:

    Normal   -> 0
    Abnormal -> 1
"""

from __future__ import annotations

import csv
from pathlib import Path

import librosa
import pandas as pd

from utils.config import CONFIGS


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = ROOT / CONFIGS["dataset"]["raw_dataset"]

METADATA_DIR = ROOT / "data" / "metadata"

INDEX_PATH = METADATA_DIR / "dataset_index.csv"


# ============================================================
# LABEL MAPPING
# ============================================================

# In PhysioNet / CinC 2016 challenge:
#   -1 -> Normal (mapped internally to 0)
#    1 -> Abnormal (mapped internally to 1)

REFERENCE_NORMAL = "-1"
REFERENCE_ABNORMAL = "1"


def convert_label(reference_label: str) -> int:
    """
    Convert reference label to standardized integer label.

    PhysioNet / CinC 2016 convention:
       -1, 'normal', 'n'   -> 0 (Normal)
        1, 'abnormal', 'a' -> 1 (Abnormal)

    Returns
    -------
    0 (Normal) or 1 (Abnormal)
    """
    cleaned = str(reference_label).strip().lower()

    if cleaned in (REFERENCE_NORMAL, "normal", "n", "0"):
        return 0

    if cleaned in (REFERENCE_ABNORMAL, "abnormal", "a"):
        return 1

    raise ValueError(
        f"Unknown reference label: {reference_label}"
    )


# ============================================================
# LOAD REFERENCE FILE
# ============================================================

def load_reference_file(reference_path: Path) -> dict[str, int]:
    """
    Load labels from one REFERENCE.csv file.

    Returns
    -------
    dict
        Mapping:

        {
            "a0001": 0,
            "a0002": 1,
            ...
        }
    """

    labels = {}

    with reference_path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:

        reader = csv.reader(file)

        for row_number, row in enumerate(reader, start=1):

            if len(row) < 2:
                continue

            recording_id = row[0].strip()
            reference_label = row[1].strip()

            if not recording_id:
                continue

            try:
                label = convert_label(reference_label)
            except ValueError as error:
                raise ValueError(
                    f"Invalid label in {reference_path} "
                    f"at row {row_number}: {row}"
                ) from error

            labels[recording_id] = label

    return labels


# ============================================================
# AUDIO INFORMATION
# ============================================================

def inspect_audio(audio_path: Path) -> tuple[int, float]:
    """
    Inspect a WAV file.

    Returns
    -------
    sample_rate : int
        Original sample rate of the recording.

    duration : float
        Duration in seconds.
    """

    sample_rate = librosa.get_samplerate(str(audio_path))

    duration = librosa.get_duration(
        path=str(audio_path)
    )

    return int(sample_rate), float(duration)


# ============================================================
# BUILD INDEX
# ============================================================

def build_dataset_index() -> pd.DataFrame:
    """
    Scan the complete raw dataset and build a metadata table.

    Returns
    -------
    pandas.DataFrame
        Dataset metadata.
    """

    if not RAW_DATA_DIR.exists():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {RAW_DATA_DIR}"
        )

    records = []

    training_dirs = sorted(
        path
        for path in RAW_DATA_DIR.iterdir()
        if path.is_dir()
        and path.name.startswith("training-")
    )

    if not training_dirs:
        raise RuntimeError(
            f"No training directories found in {RAW_DATA_DIR}"
        )

    print("=" * 70)
    print("Building Heart Sound Dataset Index")
    print("=" * 70)

    print(f"\nRaw dataset: {RAW_DATA_DIR}")
    print(f"Training groups found: {len(training_dirs)}")

    for training_dir in training_dirs:

        print(
            f"\nProcessing {training_dir.name}..."
        )

        reference_path = (
            training_dir / "REFERENCE.csv"
        )

        if not reference_path.exists():
            raise FileNotFoundError(
                f"REFERENCE.csv not found in {training_dir}"
            )

        labels = load_reference_file(
            reference_path
        )

        wav_files = sorted(
            training_dir.glob("*.wav")
        )

        print(
            f"  WAV files: {len(wav_files)}"
        )

        print(
            f"  Labels: {len(labels)}"
        )

        for audio_path in wav_files:

            recording_id = audio_path.stem

            if recording_id not in labels:

                print(
                    f"  WARNING: No label for "
                    f"{audio_path.name}"
                )

                continue

            label = labels[recording_id]

            sample_rate, duration = inspect_audio(
                audio_path
            )

            records.append(
                {
                    "recording_id": recording_id,
                    "dataset_group": training_dir.name,
                    "file_path": str(
                        audio_path.relative_to(ROOT)
                    ),
                    "label": label,
                    "label_name": (
                        "normal"
                        if label == 0
                        else "abnormal"
                    ),
                    "original_sample_rate": sample_rate,
                    "duration_seconds": duration,
                }
            )

    if not records:
        raise RuntimeError(
            "No labeled WAV recordings were found."
        )

    dataframe = pd.DataFrame(records)

    dataframe = dataframe.sort_values(
        by=[
            "dataset_group",
            "recording_id",
        ]
    ).reset_index(drop=True)

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe.to_csv(
        INDEX_PATH,
        index=False,
    )

    return dataframe


# ============================================================
# DATASET SUMMARY
# ============================================================

def print_dataset_summary(
    dataframe: pd.DataFrame,
) -> None:
    """
    Print useful statistics about the indexed dataset.
    """

    print("\n" + "=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)

    print(
        f"\nTotal recordings: "
        f"{len(dataframe)}"
    )

    print("\nGroups:")

    group_counts = dataframe[
        "dataset_group"
    ].value_counts().sort_index()

    for group, count in group_counts.items():

        print(
            f"  {group}: {count}"
        )

    print("\nLabels:")

    label_counts = dataframe[
        "label_name"
    ].value_counts()

    for label, count in label_counts.items():

        percentage = (
            count / len(dataframe) * 100
        )

        print(
            f"  {label.capitalize()}: "
            f"{count} "
            f"({percentage:.2f}%)"
        )

    print("\nOriginal sample rates:")

    sample_rate_counts = dataframe[
        "original_sample_rate"
    ].value_counts().sort_index()

    for sample_rate, count in sample_rate_counts.items():

        print(
            f"  {sample_rate} Hz: "
            f"{count}"
        )

    print("\nDuration statistics:")

    print(
        f"  Minimum: "
        f"{dataframe['duration_seconds'].min():.2f} s"
    )

    print(
        f"  Maximum: "
        f"{dataframe['duration_seconds'].max():.2f} s"
    )

    print(
        f"  Mean: "
        f"{dataframe['duration_seconds'].mean():.2f} s"
    )

    print(
        f"  Median: "
        f"{dataframe['duration_seconds'].median():.2f} s"
    )

    print(
        f"\nIndex saved to:"
        f"\n  {INDEX_PATH}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    dataframe = build_dataset_index()

    print_dataset_summary(dataframe)


if __name__ == "__main__":
    main()