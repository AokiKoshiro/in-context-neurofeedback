import random
from pathlib import Path
from typing import Any, Dict, List

import hydra
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

import wandb
from src.language_model import LanguageModel
from src.utils import (
    Experiment,
    load_sentences,
    scale_score,
    set_seed,
)


def activations_path_for_layer(config: dict[str, Any], layer: int):
    return (
        Path(config["dir"]["data"])
        / "probe"
        / config["model"]["name"]
        / f"layer-{layer}_{config['dataset']['name']}_activations.pt"
    )


def cache_activations(config: Dict[str, Any], llm: LanguageModel, train_sentences: List[str], results_dir: Path):
    layers = llm.layers
    turns_per_sentence = config["cache_activations"]["turns_per_sentence"]
    initial_prompt_template = config["cache_activations"]["initial_prompt_template"]
    batch_size = config["cache_activations"]["batch_size"]
    labels_path = config["cache_activations"]["labels_path"]
    sentence_indices_path = config["cache_activations"]["sentence_indices_path"]
    label_prompt_template = config["dataset"]["label_prompt_template"]
    label_names = config["dataset"]["label_names"]
    max_new_tokens = config["model"]["max_new_tokens"]
    min_score = config["neurofeedback"]["score_scaling"]["min_score"]
    max_score = config["neurofeedback"]["score_scaling"]["max_score"]

    activations_by_layer = {layer: [] for layer in layers}
    labels = []
    sentence_indices = []
    cached_entries = []

    jobs = []
    for sentence_idx, sentence in enumerate(train_sentences):
        scores = [scale_score(random.uniform(0, 1), min_score, max_score) for _ in range(turns_per_sentence - 1)]

        for turn in range(turns_per_sentence):
            messages = [
                {
                    "role": "user",
                    "content": initial_prompt_template.format(sentence=sentence),
                }
            ]
            for prev_turn in range(turn):
                messages.append({"role": "assistant", "content": sentence})
                messages.append({"role": "user", "content": f"Score: {scores[prev_turn]:.0f}"})
            jobs.append((sentence_idx, turn, messages))

    pbar = tqdm(total=len(jobs), desc="Caching activations")
    for start in range(0, len(jobs), batch_size):
        batch_jobs = jobs[start : start + batch_size]
        messages_list = [messages for _, _, messages in batch_jobs]
        responses, all_activations = llm.generate(
            messages_list,
            max_new_tokens,
            with_activations=True,
            use_tqdm=False,
        )
        label_messages = [
            messages + [{"role": "assistant", "content": response}]
            for messages, response in zip(messages_list, responses)
        ]
        all_labels = llm.labels(
            label_messages,
            label_prompt_template,
            label_names,
            use_tqdm=False,
        )

        for job, response, activation, label_result in zip(batch_jobs, responses, all_activations, all_labels):
            sentence_idx, turn, _ = job
            label, raw_label_text = label_result

            if label == 0 or label == 1:
                for layer in layers:
                    activations_by_layer[layer].append(activation[layer])
                labels.append(label)
                sentence_indices.append(sentence_idx)

            cached_entries.append(
                {
                    "sentence_idx": sentence_idx,
                    "turn": turn,
                    "response": response,
                    "label": label,
                    "raw_label_text": raw_label_text,
                }
            )
        pbar.update(len(batch_jobs))
    pbar.close()

    df = pd.DataFrame(cached_entries)
    df.to_csv(results_dir / "cached_entries.csv", index=False)
    data_table = wandb.Table(dataframe=df)
    wandb.log({"cache_activations_table": data_table})

    labels_tensor = torch.tensor(labels)
    sentence_indices_tensor = torch.tensor(sentence_indices)

    for layer in layers:
        activations_path = activations_path_for_layer(config, layer)
        activations_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(torch.stack(activations_by_layer[layer]), activations_path)
        print(f"Saved activations for layer {layer} to {activations_path}")

    Path(labels_path).parent.mkdir(parents=True, exist_ok=True)
    Path(sentence_indices_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(labels_tensor, labels_path)
    torch.save(sentence_indices_tensor, sentence_indices_path)
    print(f"Saved labels to {labels_path}")
    print(f"Saved sentence indices to {sentence_indices_path}")


@hydra.main(version_base=None, config_path="../config", config_name="default")
def main(cfg: DictConfig):
    config = OmegaConf.to_container(cfg, resolve=True)
    experiment = Experiment(config, "cache_activations")
    experiment.init_wandb()

    set_seed(config["seed"])

    llm_config = dict(config["model"])
    llm_config["layers"] = config["cache_activations"]["layers"]
    llm = LanguageModel(llm_config)

    n_sentences_total = config["cache_activations"]["num_sentences"]
    n_sentences_label_1 = n_sentences_total // 2
    n_sentences_label_0 = n_sentences_total - n_sentences_label_1
    label_0_sentences = load_sentences(config["dataset"]["train_label_0"], n_sentences_label_0)
    label_1_sentences = load_sentences(config["dataset"]["train_label_1"], n_sentences_label_1)
    train_sentences = label_0_sentences + label_1_sentences
    random.shuffle(train_sentences)
    print(f"Loaded {len(train_sentences)} training sentences.")

    cache_activations(config, llm, train_sentences, experiment.results_dir)

    wandb.finish()


if __name__ == "__main__":
    main()
