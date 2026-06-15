import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

import wandb
from src.utils import Experiment, set_seed


def add_bias(x):
    return torch.cat([x, torch.ones(len(x), 1, device=x.device, dtype=x.dtype)], dim=1)


def fit_probe(z, y, l2_lambda):
    w = torch.zeros(z.shape[1], 2, device=z.device, dtype=z.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS([w], max_iter=100, history_size=10, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(z @ w, y, reduction="sum")
        loss = loss + 0.5 * l2_lambda * w[:-1].square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return w.detach()


def evaluate(z, y, w):
    logits = z @ w
    loss = F.cross_entropy(logits, y).item()
    acc = 100 * (logits.argmax(dim=1) == y).float().mean().item()
    return loss, acc


def train_probe(config, activations, labels, sentence_indices, device, results_dir: Path):
    lo, hi = config["train_probe"]["l2_log_range"]
    base = config["train_probe"]["l2_log_base"]
    l2_lambdas = np.logspace(lo, hi, hi - lo + 1, base=base).tolist()
    test_ratio = config["train_probe"]["test_ratio"]
    save_path = Path(config["train_probe"]["save_path"])

    input_dim = activations.shape[1]
    print(f"Probe input dimension: {input_dim}")

    x = activations.to(device=device, dtype=torch.float32)
    y = labels.to(device=device, dtype=torch.long)
    sentence_indices = sentence_indices.to(device=device)
    z = add_bias(x)

    sentence_ids = sentence_indices.unique()
    order = torch.randperm(len(sentence_ids), device=device)
    n_test = int(len(sentence_ids) * test_ratio)
    assert 0 < n_test < len(sentence_ids), "probe.test_ratio leaves no train or test sentences"
    test = torch.isin(sentence_indices, sentence_ids[order[:n_test]])
    dev = ~test

    dev_sentence_ids = sentence_indices[dev].unique()
    dev_order = torch.randperm(len(dev_sentence_ids), device=device)
    n_val = int(len(dev_sentence_ids) * test_ratio)
    assert 0 < n_val < len(dev_sentence_ids), "probe.test_ratio leaves no fit or validation sentences"
    val = dev & torch.isin(sentence_indices, dev_sentence_ids[dev_order[:n_val]])
    fit = dev & ~val

    rows = []
    for l2_lambda in l2_lambdas:
        w = fit_probe(z[fit], y[fit], l2_lambda)
        loss, acc = evaluate(z[val], y[val], w)
        rows.append(
            {
                "l2_lambda": l2_lambda,
                "val_loss": loss,
                "val_accuracy": acc,
            }
        )
        print(f"l2_lambda={l2_lambda:g}, val_loss={loss:.6f}, val_accuracy={acc:.2f}%")

    best = min(rows, key=lambda row: row["val_loss"])
    w = fit_probe(z[dev], y[dev], best["l2_lambda"])
    train_loss, train_acc = evaluate(z[dev], y[dev], w)
    test_loss, test_acc = evaluate(z[test], y[test], w)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(w.detach().cpu(), save_path)

    metrics = {
        "best_l2_lambda": best["l2_lambda"],
        "val_loss": best["val_loss"],
        "val_accuracy": best["val_accuracy"],
        "train_loss": train_loss,
        "train_accuracy": train_acc,
        "test_loss": test_loss,
        "test_accuracy": test_acc,
    }

    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(results_dir / "l2_lambda_selection.csv", index=False)

    wandb.log(
        {
            "probe/best_l2_lambda": metrics["best_l2_lambda"],
            "probe/val_loss": metrics["val_loss"],
            "probe/val_accuracy": metrics["val_accuracy"],
            "probe/train_loss": metrics["train_loss"],
            "probe/train_accuracy": metrics["train_accuracy"],
            "probe/test_loss": metrics["test_loss"],
            "probe/test_accuracy": metrics["test_accuracy"],
            "probe/l2_lambda_selection": wandb.Table(
                columns=["l2_lambda", "val_loss", "val_accuracy"],
                data=[[row["l2_lambda"], row["val_loss"], row["val_accuracy"]] for row in rows],
            ),
        }
    )

    print(
        f"Saved probe to {save_path} with l2_lambda={best['l2_lambda']:g} "
        f"(val loss={best['val_loss']:.6f}, "
        f"test loss={test_loss:.6f}, test acc={test_acc:.2f}%)."
    )
    print(f"Saved probe results to {results_dir}")


@hydra.main(version_base=None, config_path="../config", config_name="default")
def main(cfg: DictConfig):
    config = OmegaConf.to_container(cfg, resolve=True)
    experiment = Experiment(config, "train_probe")
    experiment.init_wandb()

    set_seed(config["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    source_activations_path = config["train_probe"]["source_activations_path"]
    labels_path = config["cache_activations"]["labels_path"]
    sentence_indices_path = config["cache_activations"]["sentence_indices_path"]

    print(f"Loading data from: {source_activations_path}, {labels_path}, and {sentence_indices_path}")
    activations = torch.load(source_activations_path)
    labels = torch.load(labels_path)
    sentence_indices = torch.load(sentence_indices_path)
    print(f"Loaded {len(labels)} data points")

    train_probe(config, activations, labels, sentence_indices, device, experiment.results_dir)

    wandb.finish()


if __name__ == "__main__":
    main()
