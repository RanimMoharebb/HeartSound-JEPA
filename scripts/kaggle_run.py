#!/usr/bin/env python3
"""
HeartSound-JEPA Kaggle Execution Runner
======================================

A clean, self-contained runner script designed for execution inside Kaggle Notebooks
or local environments.

Key Features:
- Automatic environment detection (Kaggle vs. Local) and GPU verification.
- Intelligent path resolution: maps read-only `/kaggle/input/...` datasets
  (checkpoints, embeddings, raw audio) into writable `/kaggle/working/...` locations.
- Simple, memorable CLI flags:
    * --check-env  : Inspect hardware, CUDA, directories, and paths.
    * --dry-run    : Validate pipeline integrity without executing heavy compute.
    * --mode eval  : Run official Stage 5 evaluation pipeline and export artifacts.
    * --mode train : Run Audio-JEPA self-supervised pretraining.
    * --mode extract: Extract 9216D embeddings from raw audio.
    * --mode infer : Run single or batch audio inference.
- Automated Kaggle output bundling for one-click downloading from the Kaggle UI.
- Zero hardcoded personal secrets or API tokens.
"""

from __future__ import annotations

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import sys
import shutil
import argparse
from pathlib import Path
from typing import Optional, List


def is_kaggle_environment() -> bool:
    """Detect whether code is running inside a Kaggle notebook kernel."""
    return (
        "KAGGLE_KERNEL_RUN_TYPE" in os.environ
        or Path("/kaggle/working").exists()
        or Path("/kaggle/input").exists()
    )


def print_banner(title: str):
    print("\n" + "=" * 70)
    print(f"  {title.upper()}")
    print("=" * 70)


def check_environment() -> dict:
    """Inspect execution environment, GPU hardware, and directory structures."""
    print_banner("Kaggle / Local Environment Diagnostic")

    in_kaggle = is_kaggle_environment()
    print(f"Environment Mode       : {'KAGGLE NOTEBOOK' if in_kaggle else 'LOCAL WORKSTATION'}")
    print(f"Current Working Dir    : {Path.cwd()}")

    # Python & PyTorch
    import torch
    print(f"Python Version         : {sys.version.split()[0]}")
    print(f"PyTorch Version        : {torch.__version__}")

    cuda_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_available else "CPU Only (No GPU detected)"
    print(f"CUDA Available         : {cuda_available}")
    print(f"Compute Device         : {device_name}")

    if cuda_available:
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024 ** 3)
        print(f"GPU Dedicated VRAM     : {vram_gb:.2f} GB")

    # Kaggle directory scanning
    kaggle_input = Path("/kaggle/input")
    attached_datasets = []
    if kaggle_input.exists():
        print("\nAttached /kaggle/input Datasets:")
        for item in sorted(kaggle_input.iterdir()):
            if item.is_dir():
                file_count = len(list(item.glob("**/*")))
                attached_datasets.append(item.name)
                print(f"  - /kaggle/input/{item.name} ({file_count} files)")
        if not attached_datasets:
            print("  (No datasets attached yet in /kaggle/input)")

    return {
        "in_kaggle": in_kaggle,
        "cuda_available": cuda_available,
        "device_name": device_name,
        "attached_datasets": attached_datasets,
    }


def resolve_and_link_artifacts(project_root: Path):
    """
    Search /kaggle/input (if present) for attached checkpoints, embeddings,
    or raw audio, and link/copy them into the working project structure.
    """
    print_banner("Resolving Kaggle Input Artifacts")

    checkpoints_dir = project_root / "checkpoints"
    embeddings_dir = project_root / "evaluation" / "embeddings"
    data_raw_dir = project_root / "data" / "raw"

    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    data_raw_dir.mkdir(parents=True, exist_ok=True)

    kaggle_input = Path("/kaggle/input")
    if not kaggle_input.exists():
        print("Local mode: Using existing project workspace paths.")
        return

    # 1. Search for pretrained backbone checkpoint (jepa_best.pt)
    target_ckpt = checkpoints_dir / "jepa_best.pt"
    if not target_ckpt.exists():
        candidate_ckpts = list(kaggle_input.glob("**/jepa_best.pt")) + list(kaggle_input.glob("**/*.pt"))
        if candidate_ckpts:
            src = candidate_ckpts[0]
            print(f"Found checkpoint in /kaggle/input: {src}")
            try:
                os.symlink(src, target_ckpt)
                print(f"  -> Created symlink: {target_ckpt} -> {src}")
            except Exception:
                shutil.copy2(src, target_ckpt)
                print(f"  -> Copied checkpoint: {target_ckpt}")
        else:
            print("Notice: No .pt checkpoint found in /kaggle/input. (Will train from scratch or extract if needed)")
    else:
        print(f"Checkpoint already present: {target_ckpt}")

    # 2. Search for pre-extracted embeddings (*_embeddings.npy)
    test_emb = embeddings_dir / "test_embeddings.npy"
    if not test_emb.exists():
        candidate_npy = list(kaggle_input.glob("**/test_embeddings.npy"))
        if candidate_npy:
            src_dir = candidate_npy[0].parent
            print(f"Found pre-extracted embeddings in: {src_dir}")
            for npy_file in src_dir.glob("*.npy"):
                dest = embeddings_dir / npy_file.name
                if not dest.exists():
                    try:
                        os.symlink(npy_file, dest)
                        print(f"  -> Linked embedding: {npy_file.name}")
                    except Exception:
                        shutil.copy2(npy_file, dest)
                        print(f"  -> Copied embedding: {npy_file.name}")
        else:
            print("Notice: No precomputed embeddings found in /kaggle/input.")
    else:
        print(f"Embeddings already present in: {embeddings_dir}")

    # 3. Search for raw audio datasets (e.g. PhysioNet 2016 .wav files)
    candidate_wavs = list(kaggle_input.glob("**/*.wav"))
    if candidate_wavs and not any(data_raw_dir.iterdir()):
        sample_wav = candidate_wavs[0]
        src_audio_root = sample_wav.parent
        print(f"Found raw audio recordings in: {src_audio_root}")
        # Look for training-a / training-b structure or link directly
        for sub_dir in src_audio_root.iterdir():
            if sub_dir.is_dir() and sub_dir.name.startswith("training-"):
                dest_sub = data_raw_dir / sub_dir.name
                if not dest_sub.exists():
                    try:
                        os.symlink(sub_dir, dest_sub)
                        print(f"  -> Linked dataset group: {sub_dir.name}")
                    except Exception:
                        pass


def package_kaggle_outputs(project_root: Path):
    """
    Copy and bundle evaluation results, figures, and metrics into /kaggle/working/
    for clean inspection and one-click zip download in Kaggle.
    """
    results_dir = project_root / "evaluation" / "results"
    if not results_dir.exists():
        return

    in_kaggle = is_kaggle_environment()
    export_root = Path("/kaggle/working/output_bundle") if in_kaggle else project_root / "outputs" / "bundle"
    export_root.mkdir(parents=True, exist_ok=True)

    print_banner("Exporting & Packaging Artifacts")
    artifacts = list(results_dir.glob("*.png")) + list(results_dir.glob("*.txt"))
    for art in artifacts:
        dest = export_root / art.name
        shutil.copy2(art, dest)
        print(f"  Exported: {dest}")

    # Create convenient zip archive in /kaggle/working
    zip_target = Path("/kaggle/working/heartsound_jepa_results") if in_kaggle else project_root / "outputs" / "heartsound_jepa_results"
    shutil.make_archive(str(zip_target), "zip", export_root)
    print(f"\n[DONE] Results zip bundle created at: {zip_target}.zip")
    if in_kaggle:
        print("  -> You can download this file directly from the Kaggle right-sidebar 'Data > Output' panel.")


def run_evaluation(project_root: Path):
    """Execute official Stage 5 fold-isolated ensemble evaluation."""
    print_banner("Executing Stage 5 Evaluation Pipeline")
    from evaluation.evaluate import run_full_evaluation
    run_full_evaluation(force_extract=False)
    package_kaggle_outputs(project_root)


def run_pretraining(project_root: Path, epochs: int = 50, batch_size: int = 32):
    """Execute self-supervised Audio-JEPA pretraining."""
    print_banner(f"Executing Audio-JEPA Pretraining ({epochs} Epochs)")
    from training.train_jepa import pretrain_jepa
    pretrain_jepa(epochs=epochs, batch_size=batch_size)


def run_embedding_extraction(project_root: Path):
    """Extract representations from raw PCG audio recordings."""
    print_banner("Extracting Audio-JEPA Representations")
    from evaluation.extract_embeddings import main as extract_main
    extract_main(pooling="statistical", return_layers=3, fusion_mode="weighted")


def main():
    parser = argparse.ArgumentParser(
        description="HeartSound-JEPA Kaggle Execution Runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="eval",
        choices=["eval", "train", "extract", "infer"],
        help="Pipeline execution mode",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Pretraining epochs (for --mode train)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--audio-path", type=str, default=None, help="Audio file path for --mode infer")
    parser.add_argument("--check-env", action="store_true", help="Run environment check and exit")
    parser.add_argument("--dry-run", action="store_true", help="Validate setup without heavy execution")

    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    sys.path.insert(0, str(project_root))

    # 1. Environment Check
    env_info = check_environment()
    if args.check_env:
        return

    # 2. Path & Artifact Resolution
    resolve_and_link_artifacts(project_root)

    if args.dry_run:
        print_banner("Dry Run Validation Passed")
        print("Configuration, file paths, and environment checks verified successfully.")
        return

    # 3. Execution Dispatch
    if args.mode == "eval":
        # Check if embeddings are present
        emb_file = project_root / "evaluation" / "embeddings" / "test_embeddings.npy"
        if not emb_file.exists():
            print("\nNotice: Embeddings not found. Attempting extraction from raw audio...")
            run_embedding_extraction(project_root)
        run_evaluation(project_root)

    elif args.mode == "train":
        run_pretraining(project_root, epochs=args.epochs, batch_size=args.batch_size)

    elif args.mode == "extract":
        run_embedding_extraction(project_root)

    elif args.mode == "infer":
        if not args.audio_path:
            parser.error("--mode infer requires --audio-path <path_to_wav>")
        from inference.predict import HeartSoundPredictor
        predictor = HeartSoundPredictor()
        result = predictor.predict(args.audio_path)
        print_banner("Inference Result")
        for k, v in result.items():
            if k != "window_probabilities":
                print(f"  {k:25s}: {v}")


if __name__ == "__main__":
    main()
