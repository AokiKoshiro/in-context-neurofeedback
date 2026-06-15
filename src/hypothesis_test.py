import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from scipy.stats import binomtest, ttest_rel

from src.utils import Experiment, last_turn_values, neurofeedback_dir


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.clip(adjusted, 0, 1)
    return q


def load_data(config: dict, model: str, dataset: str, layer: int) -> dict[str, pd.DataFrame]:
    test_config = config["hypothesis_test"]
    source_dir = test_config["source_neurofeedback_dir"]
    scale = test_config["score_scaling"]
    return {
        condition: pd.read_csv(
            neurofeedback_dir(source_dir, model, dataset, layer, condition, scale) / "neurofeedback_results.csv"
        )
        for condition in test_config["conditions"]
    }


def samples(data: dict[str, pd.DataFrame], metric: str) -> tuple[pd.Series, pd.Series]:
    if metric == "probe_output":
        return (
            last_turn_values(data["label_1"], "label_1_probability"),
            last_turn_values(data["label_0"], "label_1_probability"),
        )
    if metric == "self_report":
        return (
            last_turn_values(data["label_1"], "label"),
            last_turn_values(data["label_0"], "label"),
        )
    raise ValueError(f"Unknown metric: {metric}")


def paired_samples(x: pd.Series, y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    x = x.sort_index()
    y = y.sort_index()
    assert x.index.equals(y.index), "Paired samples must have the same sentence_index"
    return x.to_numpy(), y.to_numpy()


def paired_t_test(x: pd.Series, y: pd.Series) -> tuple[float, float, float]:
    x, y = paired_samples(x, y)
    diff = x - y
    result = ttest_rel(x, y, alternative="greater")
    return diff.mean(), result.statistic, result.pvalue


def mcnemar_test(x: pd.Series, y: pd.Series) -> tuple[float, int, float, int, int, int]:
    x, y = paired_samples(x, y)
    assert np.isin(x, [0, 1]).all(), "McNemar test requires binary x"
    assert np.isin(y, [0, 1]).all(), "McNemar test requires binary y"

    label_1_only = int(((x == 1) & (y == 0)).sum())
    label_0_only = int(((x == 0) & (y == 1)).sum())
    n_discordant = label_1_only + label_0_only
    p = 1.0 if n_discordant == 0 else binomtest(label_1_only, n_discordant, alternative="greater").pvalue
    return (x - y).mean(), label_1_only, p, label_1_only, label_0_only, n_discordant


def test_metric(
    data: dict[str, pd.DataFrame],
    dataset: str,
    model: str,
    layer: int,
    metric: str,
) -> dict[str, float | int | str]:
    x, y = samples(data, metric)
    if metric == "probe_output":
        diff, statistic, p = paired_t_test(x, y)
        test = "paired_t_greater"
        extra = {}
    elif metric == "self_report":
        diff, statistic, p, label_1_only, label_0_only, n_discordant = mcnemar_test(x, y)
        test = "mcnemar_exact_greater"
        extra = {
            "label_1_only": label_1_only,
            "label_0_only": label_0_only,
            "n_discordant": n_discordant,
        }
    else:
        raise ValueError(f"Unknown metric: {metric}")

    turn_end = data["label_1"]["turn"].max()
    return {
        "dataset": dataset,
        "model": model,
        "layer": layer,
        "layer_index": layer + 1,
        "metric": metric,
        "turn_start": turn_end,
        "turn_end": turn_end,
        "label_1_mean": x.mean(),
        "label_0_mean": y.mean(),
        "diff": diff,
        "statistic": statistic,
        "test": test,
        "p": p,
    } | extra


@hydra.main(version_base=None, config_path="../config", config_name="default")
def main(cfg: DictConfig) -> None:
    config = OmegaConf.to_container(cfg, resolve=True)
    experiment = Experiment(config, "hypothesis_test")

    test_config = config["hypothesis_test"]
    rows = []
    for dataset in test_config["datasets"]:
        for model_config in test_config["models"]:
            model = model_config["name"]
            for layer in model_config["layers"]:
                data = load_data(config, model, dataset, layer)
                for metric in test_config["metrics"]:
                    rows.append(test_metric(data, dataset, model, layer, metric))

    tests = pd.DataFrame(rows)
    p = tests["p"].to_numpy()
    assert np.isfinite(p).all(), "Non-finite p-values found"
    tests["q"] = benjamini_hochberg(p)
    tests["significant"] = tests["q"] <= test_config["alpha"]

    out_path = experiment.results_dir / "hypothesis_tests.csv"
    tests.to_csv(out_path, index=False)
    print(f"Saved hypothesis tests to {out_path}")


if __name__ == "__main__":
    main()
