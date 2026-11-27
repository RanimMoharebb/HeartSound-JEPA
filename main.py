"""
HeartSound-JEPA Main Command-Line Interface.

Usage:
    python main.py --mode preprocess-test
    python main.py --mode pretrain [--epochs 50] [--batch-size 32]
    python main.py --mode extract-embeddings [--checkpoint checkpoints/jepa_best.pt]
    python main.py --mode evaluate
    python main.py --mode train-classifier [--epochs 40]
    python main.py --mode predict --audio-path data/raw/training-a/a0001.wav
"""

from __future__ import annotations

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import argparse
from pathlib import Path

from utils.logger import setup_logger


def main():
    parser = argparse.ArgumentParser(
        description="HeartSound-JEPA: Self-Supervised Heart Sound Representation Learning"
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=[
            "preprocess-test",
            "pretrain",
            "extract-embeddings",
            "evaluate",
            "train-classifier",
            "predict",
            "batch-predict",
        ],
        help="Pipeline execution mode",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint")
    parser.add_argument("--pooling", type=str, default="statistical", help="Pooling type: statistical, mean, attention")
    parser.add_argument("--audio-path", type=str, default=None, help="Path to single audio file for prediction")
    parser.add_argument("--input-dir", type=str, default=None, help="Directory for batch inference")
    parser.add_argument("--output-csv", type=str, default="outputs/predictions.csv", help="Output path for batch inference")

    args = parser.parse_args()
    logger = setup_logger("HeartSound-JEPA")

    if args.mode == "preprocess-test":
        from tests.test_preprocessing import main as test_prep_main
        logger.info("Executing preprocessing verification test...")
        # Run test script directly
        import subprocess
        subprocess.run(["python", "-m", "tests.test_preprocessing"], check=True)

    elif args.mode == "pretrain":
        from training.train_jepa import pretrain_jepa
        pretrain_jepa(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
        )

    elif args.mode == "extract-embeddings":
        from evaluation.extract_embeddings import main as extract_main
        extract_main(checkpoint_path=args.checkpoint, pooling=args.pooling)

    elif args.mode == "evaluate":
        from evaluation.evaluate import run_full_evaluation
        run_full_evaluation(pooling=args.pooling)

    elif args.mode == "train-classifier":
        from training.train_classifier import train_classifier
        train_classifier(
            checkpoint_path=args.checkpoint,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            pooling=args.pooling,
        )

    elif args.mode == "predict":
        if not args.audio_path:
            parser.error("--audio-path is required when --mode predict is selected.")
        from inference.predict import predict_file
        res = predict_file(args.audio_path)
        logger.info("\n" + "=" * 50)
        logger.info(f"File       : {res['file_path']}")
        logger.info(f"Prediction : {res['prediction']}")
        logger.info(f"Prob(Abn)  : {res['probability_abnormal']:.4f}")
        logger.info(f"Confidence : {res['confidence']*100:.2f}%")
        logger.info(f"Windows    : {res['num_windows']}")
        logger.info("=" * 50)

    elif args.mode == "batch-predict":
        if not args.input_dir:
            parser.error("--input-dir is required when --mode batch-predict is selected.")
        from inference.recording_inference import run_batch_inference
        run_batch_inference(args.input_dir, output_csv=args.output_csv, jepa_checkpoint=args.checkpoint)


if __name__ == "__main__":
    main()
