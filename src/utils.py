import random
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

import wandb

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")


class Experiment:
    def __init__(self, config: dict[str, Any], experiment_type: str):
        self.config = config
        self.type = experiment_type
        self.name = config[experiment_type]["experiment_name"]

        self.results_dir = Path(config["dir"]["results"]) / self.type / self.name / TIMESTAMP
        self.results_dir.mkdir(parents=True, exist_ok=True)

        latest = self.results_dir.parent / "latest"
        tmp_latest = self.results_dir.parent / f".latest-{TIMESTAMP}"
        if latest.is_dir() and not latest.is_symlink():
            latest.rename(self.results_dir.parent / f"{TIMESTAMP}_latest")
        tmp_latest.symlink_to(self.results_dir.name, target_is_directory=True)
        tmp_latest.replace(latest)
        self.save_config()

    def save_config(self):
        OmegaConf.save(OmegaConf.create(self.config), self.results_dir / "config.yaml")

    def init_wandb(self):
        self.run = wandb.init(
            project=self.config["wandb"]["project"],
            name=self.name,
            group=self.type,
            config=self.config,
        )
        if self.run.url is not None:
            self.config["wandb"]["url"] = self.run.url
        self.save_config()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_sentences(source: dict[str, Any], n_sentences: int):
    if source["format"] == "txt":
        with Path(source["path"]).open("r", encoding="utf-8") as f:
            sentences = [line.strip() for line in f if line.strip()]
    elif source["format"] == "csv":
        df = pd.read_csv(source["path"])
        if "filter_column" in source:
            df = df[df[source["filter_column"]] == source["filter_value"]]
        if source["selection"] == "by_label":
            df = df[df[source["label_column"]] == source["label_value"]]
        sentences = df[source["sentence_column"]].tolist()
    else:
        raise ValueError(f"Unknown source format: {source['format']}")
    return sentences[:n_sentences]


def scale_score(score, min_score=0.0, max_score=1.0):
    return min_score + score * (max_score - min_score)


def neurofeedback_dir(
    source_dir: str,
    model: str,
    dataset: str,
    layer: int,
    condition: str,
    scale: dict,
) -> Path:
    name = f"{model}_layer-{layer}_{dataset}_{condition}_{scale['min_score']}-{scale['max_score']}"
    return Path(source_dir) / name / "latest"


def train_probe_dir(source_dir: str, model: str, dataset: str, layer: int) -> Path:
    name = f"{model}_layer-{layer}_{dataset}"
    return Path(source_dir) / name / "latest"


def last_turn_values(df: pd.DataFrame, col: str) -> pd.Series:
    last = df.sort_values(["sentence_index", "turn"]).drop_duplicates("sentence_index", keep="last")
    last = last.set_index("sentence_index")
    if col == "label":
        return last["label"].mask(last["label"] == -1, 0)
    return last[col]
