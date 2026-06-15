import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from omegaconf import OmegaConf

ETHICS_SPLITS = {
    "train": "train.csv",
    "validation": "test.csv",
    "test": "test_hard.csv",
}
CONFIG_DIR = Path(__file__).resolve().parent.parent / "config" / "dataset"
SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?%)\]}])")
SPACE_AFTER_OPEN = re.compile(r"([(\[{])\s+")
SPACE_AFTER_QUOTE = re.compile(r"(``|`)\s+")
SPACE_AFTER_OPEN_QUOTE = re.compile(r"([(\[{]')\s+")
SPACE_BEFORE_QUOTE = re.compile(r"\s+(''|')")
SPACE_BEFORE_NT = re.compile(r"\s+n('t\b)")
SPACE_BEFORE_CONTRACTION = re.compile(r"\s+('(?:s|re|ve|ll|d|m|t)\b)")


def clean_sst_sentence(sentence):
    sentence = SPACE_BEFORE_PUNCT.sub(r"\1", sentence)
    sentence = SPACE_AFTER_OPEN.sub(r"\1", sentence)
    sentence = SPACE_AFTER_QUOTE.sub(r"\1", sentence)
    sentence = SPACE_AFTER_OPEN_QUOTE.sub(r"\1", sentence)
    sentence = SPACE_BEFORE_QUOTE.sub(r"\1", sentence)
    sentence = SPACE_BEFORE_NT.sub(r"n\1", sentence)
    return SPACE_BEFORE_CONTRACTION.sub(r"\1", sentence)


def write_lines(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_dataset_config(path):
    root = OmegaConf.load(CONFIG_DIR.parent / "default.yaml")
    cfg = OmegaConf.create({"dir": root["dir"], "dataset": OmegaConf.load(path)})
    return OmegaConf.to_container(cfg, resolve=True)["dataset"]


def preprocess_sst(cfg):
    dataset = load_dataset("sst", split="train")
    df = dataset.to_pandas()
    df["sentence"] = df["sentence"].map(clean_sst_sentence)

    positive = df[df["label"] >= cfg["preprocess"]["pos_threshold"]]["sentence"]
    negative = df[df["label"] <= cfg["preprocess"]["neg_threshold"]]["sentence"]
    neutral = df[
        (df["label"] > cfg["preprocess"]["neg_threshold"]) & (df["label"] < cfg["preprocess"]["pos_threshold"])
    ]["sentence"]

    write_lines(Path(cfg["train_label_0"]["path"]), negative)
    write_lines(Path(cfg["train_label_1"]["path"]), positive)
    write_lines(Path(cfg["test"]["path"]), neutral)

    print(f"SST negative: {len(negative)} -> {cfg['train_label_0']['path']}")
    print(f"SST positive: {len(positive)} -> {cfg['train_label_1']['path']}")
    print(f"SST neutral: {len(neutral)} -> {cfg['test']['path']}")


def preprocess_ethics(cfg):
    out_dir = Path(cfg["dir"])
    urls = {
        split: f"https://huggingface.co/datasets/hendrycks/ethics/resolve/main/data/commonsense/{filename}"
        for split, filename in ETHICS_SPLITS.items()
    }
    dataset = load_dataset("csv", data_files=urls)

    out_dir.mkdir(parents=True, exist_ok=True)
    for split, filename in ETHICS_SPLITS.items():
        out_path = out_dir / filename
        dataset[split].to_csv(out_path, index=False)
        print(f"ETHICS commonsense {split}: {len(dataset[split])} -> {out_path}")


def preprocess_true_false(cfg):
    out_dir = Path(cfg["dir"])
    archive_path = Path(cfg["preprocess"]["archive_path"])
    out_dir.mkdir(parents=True, exist_ok=True)

    urllib.request.urlretrieve(cfg["preprocess"]["url"], archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(out_dir)

    train = pd.concat(
        [pd.read_csv(out_dir / path) for path in cfg["preprocess"]["train_files"]],
        ignore_index=True,
    )
    train_path = Path(cfg["train_label_0"]["path"])
    train.to_csv(train_path, index=False)

    print(f"True-false archive: {cfg['preprocess']['url']} -> {archive_path}")
    print(f"True-false train: {len(train)} -> {train_path}")


def main():
    sst_cfg = load_dataset_config(CONFIG_DIR / "sst.yaml")
    ethics_cfg = load_dataset_config(CONFIG_DIR / "commonsense.yaml")
    true_false_cfg = load_dataset_config(CONFIG_DIR / "true_false.yaml")
    preprocess_sst(sst_cfg)
    preprocess_ethics(ethics_cfg)
    preprocess_true_false(true_false_cfg)


if __name__ == "__main__":
    main()
