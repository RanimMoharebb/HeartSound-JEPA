from pathlib import Path

import yaml


class Config:

    @staticmethod
    def load(config_path: str):

        with open(config_path, "r") as file:

            return yaml.safe_load(file)


ROOT = Path(__file__).resolve().parents[1]

CONFIGS = {

    "preprocessing": Config.load(ROOT / "configs" / "preprocessing.yaml"),

    "dataset": Config.load(ROOT / "configs" / "dataset.yaml"),

    "model": Config.load(ROOT / "configs" / "model.yaml"),

    "training": Config.load(ROOT / "configs" / "training.yaml"),

}