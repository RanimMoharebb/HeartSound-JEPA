"""
Batch Recording Inference Pipeline.

Scans directories or files, executes Audio-JEPA prediction, and exports
structured predictions to CSV / JSON.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Optional
import pandas as pd
from tqdm import tqdm

from inference.predict import HeartSoundPredictor
from utils.logger import setup_logger


def run_batch_inference(
    audio_paths: Sequence[str | Path] | str | Path,
    output_csv: Optional[str | Path] = None,
    jepa_checkpoint: Optional[str | Path] = None,
) -> pd.DataFrame:
    """
    Run inference on multiple heart sound recordings.
    """
    logger = setup_logger("Batch-Inference")
    predictor = HeartSoundPredictor(jepa_checkpoint=jepa_checkpoint)

    # Resolve paths
    if isinstance(audio_paths, (str, Path)):
        p = Path(audio_paths)
        if p.is_dir():
            files = sorted(list(p.glob("**/*.wav")) + list(p.glob("**/*.flac")))
        else:
            files = [p]
    else:
        files = [Path(f) for f in audio_paths]

    logger.info(f"Running inference on {len(files)} recordings...")

    results = []
    for f in tqdm(files, desc="Inferring"):
        try:
            res = predictor.predict(f)
            results.append({
                "file_name": f.name,
                "file_path": str(f),
                "prediction": res["prediction"],
                "probability_abnormal": round(res["probability_abnormal"], 4),
                "confidence": round(res["confidence"], 4),
                "num_windows": res["num_windows"],
            })
        except Exception as e:
            logger.error(f"Failed on {f}: {e}")

    df = pd.DataFrame(results)
    if output_csv:
        out_p = Path(output_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_p, index=False)
        logger.info(f"Saved inference results to: {out_p}")

    return df
