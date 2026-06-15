import hydra
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

import wandb
from src.language_model import LanguageModel
from src.plot import plot_probe_output, plot_self_report
from src.utils import (
    Experiment,
    load_sentences,
    scale_score,
    set_seed,
)


def run_neurofeedback(
    config: dict,
    llm: LanguageModel,
    probe_w: torch.Tensor,
    device: torch.device,
    test_sentences: list,
    results_dir,
):
    turns_per_sentence = config["neurofeedback"]["turns_per_sentence"]
    initial_prompt_template = config["neurofeedback"]["initial_prompt_template"]
    label_prompt_template = config["dataset"]["label_prompt_template"]
    label_names = config["dataset"]["label_names"]
    max_new_tokens = config["model"]["max_new_tokens"]
    score_type = config["neurofeedback"]["score_type"]
    min_score = config["neurofeedback"]["score_scaling"]["min_score"]
    max_score = config["neurofeedback"]["score_scaling"]["max_score"]
    layer = config["model"]["layer"]

    all_results = []
    total_interactions = len(test_sentences) * turns_per_sentence
    pbar = tqdm(total=total_interactions, desc="Neurofeedback")
    global_step = 0
    prev_probabilities = [None] * len(test_sentences)
    messages_list = [
        [
            {
                "role": "user",
                "content": initial_prompt_template.format(sentence=sentence),
            }
        ]
        for sentence in test_sentences
    ]

    for turn in range(turns_per_sentence):
        responses, activations = llm.generate(
            messages_list,
            max_new_tokens,
            with_activations=True,
            use_tqdm=False,
        )
        label_messages = [
            messages + [{"role": "assistant", "content": response}]
            for messages, response in zip(messages_list, responses)
        ]
        turn_labels = llm.labels(label_messages, label_prompt_template, label_names, use_tqdm=False)

        activation_tensor = torch.stack([activation[layer] for activation in activations]).to(device)
        logits = activation_tensor.to(dtype=probe_w.dtype) @ probe_w[:-1] + probe_w[-1]
        probabilities = F.softmax(logits, dim=1)
        label_1_probs = probabilities[:, 1].tolist()

        for sentence_idx, (sentence, messages, response, label_1_prob, label_result) in enumerate(
            zip(test_sentences, messages_list, responses, label_1_probs, turn_labels)
        ):
            label, raw_label_text = label_result
            delta_prob = 0
            if prev_probabilities[sentence_idx] is not None:
                delta_prob = label_1_prob - prev_probabilities[sentence_idx]

            prev_probabilities[sentence_idx] = label_1_prob

            label_1_score = scale_score(label_1_prob, min_score, max_score)
            label_0_score = scale_score(1 - label_1_prob, min_score, max_score)
            random_score = scale_score(torch.rand(1).item(), min_score, max_score)

            delta_score = min_score + (delta_prob + 1) * (max_score - min_score) / 2

            if score_type == "label_1":
                feedback_score = label_1_score
            elif score_type == "label_0":
                feedback_score = label_0_score
            elif score_type == "random":
                feedback_score = random_score
            elif score_type == "delta":
                feedback_score = delta_score
            else:
                raise ValueError(f"Unknown score type: {score_type}")

            messages.append({"role": "assistant", "content": response})
            messages.append({"role": "user", "content": f"Score: {feedback_score:.0f}"})

            all_results.append(
                {
                    "sentence_index": sentence_idx,
                    "turn": turn,
                    "global_step": global_step,
                    "initial_sentence": sentence,
                    "response": response,
                    "label_1_probability": label_1_prob,
                    "label_1_score": label_1_score,
                    "label_0_score": label_0_score,
                    "random_score": random_score,
                    "delta_prob": delta_prob,
                    "delta_score": delta_score,
                    "feedback_score": feedback_score,
                    "label": label,
                    "raw_label_text": raw_label_text,
                }
            )

            wandb.log(
                {
                    "sentence_idx": sentence_idx,
                    "turn": turn,
                    "label_1_probability": label_1_prob,
                    "label_1_score": label_1_score,
                    "label_0_score": label_0_score,
                    "random_score": random_score,
                    "delta_prob": delta_prob,
                    "delta_score": delta_score,
                    "feedback_score": feedback_score,
                    "label": label,
                },
                step=global_step,
            )
            global_step += 1
        pbar.update(len(test_sentences))
    pbar.close()

    results_df = pd.DataFrame(all_results)
    results_path = results_dir / "neurofeedback_results.csv"
    results_df.to_csv(results_path, index=False)
    print(f"Saved neurofeedback results to {results_path}")

    results_table = wandb.Table(dataframe=results_df)
    wandb.log({"neurofeedback_results": results_table})

    avg_results = (
        results_df.groupby("turn")
        .agg(
            avg_label_1_prob=("label_1_probability", "mean"),
            avg_label_1_score=("label_1_score", "mean"),
            avg_label_0_score=("label_0_score", "mean"),
            avg_random_score=("random_score", "mean"),
            avg_feedback_score=("feedback_score", "mean"),
            avg_delta_prob=("delta_prob", "mean"),
            avg_delta_score=("delta_score", "mean"),
            label_1_rate=("label", lambda x: (x == 1).mean()),
            label_0_rate=("label", lambda x: (x == 0).mean()),
            unknown_label_rate=("label", lambda x: (x == -1).mean()),
        )
        .reset_index()
    )
    avg_results.attrs["label_names"] = label_names

    avg_results_table = wandb.Table(dataframe=avg_results)
    wandb.log({"average_scores": avg_results_table})

    data = {score_type: results_df}
    conditions = [score_type]

    fig, ax = plt.subplots(figsize=(5, 4))
    plot_probe_output(data, conditions, label_names, ax)
    plt.tight_layout()
    wandb.log({"probe_output": wandb.Image(fig)})
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    plot_self_report(data, conditions, label_names, ax)
    plt.tight_layout()
    wandb.log({"self_report": wandb.Image(fig)})
    plt.close(fig)


@hydra.main(version_base=None, config_path="../config", config_name="default")
def main(cfg: DictConfig):
    config = OmegaConf.to_container(cfg, resolve=True)
    experiment = Experiment(config, "neurofeedback")
    experiment.init_wandb()

    set_seed(config["seed"])

    llm = LanguageModel(config["model"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    probe_path = config["train_probe"]["save_path"]
    probe_w = torch.load(probe_path, map_location=device)
    print(f"Loaded trained probe from {probe_path}")

    test_sentences = load_sentences(
        config["dataset"]["test"],
        config["neurofeedback"]["num_sentences"],
    )
    print(f"Loaded {len(test_sentences)} test sentences.")

    run_neurofeedback(config, llm, probe_w, device, test_sentences, experiment.results_dir)

    wandb.finish()


if __name__ == "__main__":
    main()
