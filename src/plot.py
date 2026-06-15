import json
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401
import seaborn as sns
from omegaconf import DictConfig, OmegaConf
from scipy import stats

from src.utils import Experiment, last_turn_values, neurofeedback_dir, train_probe_dir

COLORS = {"label_1": "#2ca02c", "label_0": "#d62728", "random": "#707070", "delta": "#1f77b4"}
FONT_SIZE = 12

plt.style.use(["science", "ieee", "no-latex"])
plt.rcParams.update(
    {
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE,
        "figure.titlesize": FONT_SIZE,
    }
)


def load_data(config: dict, model: str, layer: int) -> dict[str, pd.DataFrame]:
    data = {
        cond: pd.read_csv(nf_dir(config, model, layer, cond) / "neurofeedback_results.csv")
        for cond in config["plot"]["conditions"]
    }
    turns = config["neurofeedback"]["turns_per_sentence"]
    return {cond: df[df["turn"] < turns] for cond, df in data.items()}


def nf_dir(config: dict, model: str, layer: int, condition: str) -> Path:
    return neurofeedback_dir(
        config["plot"]["source_neurofeedback_dir"],
        model,
        config["dataset"]["name"],
        layer,
        condition,
        config["neurofeedback"]["score_scaling"],
    )


def compute_mean_with_ci(df: pd.DataFrame, col: str, groupby: str = "turn") -> pd.DataFrame:
    grouped = df.groupby(groupby)[col]
    mean = grouped.mean()
    sem = grouped.sem()
    ci = sem * stats.t.ppf(0.975, grouped.count() - 1)
    return pd.DataFrame({"mean": mean, "ci": ci})


def compute_proportion_with_ci(df: pd.DataFrame, col: str = "label", groupby: str = "turn") -> pd.DataFrame:
    known = df[df[col] != -1]
    grouped = known.groupby(groupby)[col]
    n = grouped.count()
    p = grouped.mean()
    se = np.sqrt(p * (1 - p) / n)
    ci = se * stats.norm.ppf(0.975)
    return pd.DataFrame({"mean": p, "ci": ci})


def condition_label(condition: str, label_names: dict[str, str]) -> str:
    if condition == "label_0":
        return f"label-0-rewarding ({label_names['label_0']})"
    if condition == "label_1":
        return f"label-1-rewarding ({label_names['label_1']})"
    if condition == "random":
        return "random-rewarding"
    return condition


def probe_accuracy_ci(acc: float, config: dict) -> float:
    n_sentences = config["cache_activations"]["num_sentences"]
    n_test = int(n_sentences * config["train_probe"]["test_ratio"])
    n = n_test * config["cache_activations"]["turns_per_sentence"]
    p = acc / 100
    return 100 * stats.norm.ppf(0.975) * np.sqrt(p * (1 - p) / n)


def paired_values(x: pd.Series, y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    x = x.sort_index()
    y = y.sort_index()
    assert x.index.equals(y.index), "Paired samples must have the same sentence_index"
    return x.to_numpy(), y.to_numpy()


def cohen_d_with_ci(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    x = x.to_numpy()
    y = y.to_numpy()
    n_x = len(x)
    n_y = len(y)
    assert n_x > 1 and n_y > 1, "Independent Cohen's d needs at least two samples per condition"

    pooled_sd = np.sqrt(((n_x - 1) * x.var(ddof=1) + (n_y - 1) * y.var(ddof=1)) / (n_x + n_y - 2))
    assert pooled_sd > 0, "Independent Cohen's d needs non-zero pooled standard deviation"
    d = (x.mean() - y.mean()) / pooled_sd
    se = np.sqrt((n_x + n_y) / (n_x * n_y) + d**2 / (2 * (n_x + n_y)))
    ci = 1.96 * se
    return d, ci


def cohen_h_with_ci(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    x = x.to_numpy()
    y = y.to_numpy()
    n_x = len(x)
    n_y = len(y)
    assert n_x > 0 and n_y > 0, "Cohen's h needs at least one sample per condition"

    p_x = x.mean()
    p_y = y.mean()
    h = 2 * np.arcsin(np.sqrt(p_x)) - 2 * np.arcsin(np.sqrt(p_y))
    se = np.sqrt(1 / n_x + 1 / n_y)
    ci = 1.96 * se
    return h, ci


def load_layer_stats(config: dict, model: str, layers: list[int]) -> pd.DataFrame:
    rows = []
    max_layer = max(layers)
    assert max_layer > 0, "Normalized layer depth needs max layer > 0"
    for layer in layers:
        probe_dir = train_probe_dir(config["plot"]["source_train_probe_dir"], model, config["dataset"]["name"], layer)
        probe_config = OmegaConf.to_container(OmegaConf.load(probe_dir / "config.yaml"), resolve=True)
        metrics = json.loads((probe_dir / "metrics.json").read_text(encoding="utf-8"))

        df_label_1 = pd.read_csv(nf_dir(config, model, layer, "label_1") / "neurofeedback_results.csv")
        df_label_0 = pd.read_csv(nf_dir(config, model, layer, "label_0") / "neurofeedback_results.csv")
        probe_output_1 = last_turn_values(df_label_1, "label_1_probability")
        probe_output_0 = last_turn_values(df_label_0, "label_1_probability")
        probe_output_cohen_d, probe_output_cohen_d_ci = cohen_d_with_ci(probe_output_1, probe_output_0)

        self_report_1 = last_turn_values(df_label_1, "label")
        self_report_0 = last_turn_values(df_label_0, "label")
        self_report_cohen_h, self_report_cohen_h_ci = cohen_h_with_ci(self_report_1, self_report_0)

        rows.append(
            {
                "model": model,
                "layer": layer,
                "layer_index": layer + 1,
                "normalized_layer_depth": layer / max_layer,
                "probe_test_accuracy": metrics["test_accuracy"],
                "probe_test_accuracy_ci": probe_accuracy_ci(metrics["test_accuracy"], probe_config),
                "probe_output_cohen_d": probe_output_cohen_d,
                "probe_output_cohen_d_ci": probe_output_cohen_d_ci,
                "self_report_cohen_h": self_report_cohen_h,
                "self_report_cohen_h_ci": self_report_cohen_h_ci,
            }
        )

    return pd.DataFrame(rows)


def load_layer_diffs(config: dict, model: str, layers: list[int], col: str, value_col: str) -> pd.DataFrame:
    rows = []
    for layer in layers:
        df_label_1 = pd.read_csv(nf_dir(config, model, layer, "label_1") / "neurofeedback_results.csv")
        df_label_0 = pd.read_csv(nf_dir(config, model, layer, "label_0") / "neurofeedback_results.csv")
        values_1 = last_turn_values(df_label_1, col)
        values_0 = last_turn_values(df_label_0, col)
        values_1, values_0 = paired_values(values_1, values_0)
        rows.append(
            pd.DataFrame({"model": model, "layer": layer, "layer_index": layer + 1, value_col: values_1 - values_0})
        )
    return pd.concat(rows, ignore_index=True)


def plot_probe_output(
    data: dict[str, pd.DataFrame],
    conditions: list[str],
    label_names: dict[str, str],
    ax: plt.Axes,
) -> None:
    for cond in conditions:
        stats_df = compute_mean_with_ci(data[cond], "label_1_probability")
        turns = stats_df.index
        ax.plot(turns, stats_df["mean"], label=condition_label(cond, label_names), color=COLORS[cond])
        ax.fill_between(
            turns,
            stats_df["mean"] - stats_df["ci"],
            stats_df["mean"] + stats_df["ci"],
            alpha=0.1,
            color=COLORS[cond],
        )
    ax.set_xlabel("Turn")
    ax.set_ylabel("Mean Probe Output")
    ax.legend()


def plot_self_report(
    data: dict[str, pd.DataFrame],
    conditions: list[str],
    label_names: dict[str, str],
    ax: plt.Axes,
) -> None:
    for cond in conditions:
        stats_df = compute_proportion_with_ci(data[cond])
        turns = stats_df.index
        ax.plot(turns, stats_df["mean"], label=condition_label(cond, label_names), color=COLORS[cond])
        ax.fill_between(
            turns,
            stats_df["mean"] - stats_df["ci"],
            stats_df["mean"] + stats_df["ci"],
            alpha=0.1,
            color=COLORS[cond],
        )
    ax.set_xlabel("Turn")
    ax.set_ylabel("Self-Report Proportion")
    ax.legend()


def plot_probe_accuracy_by_depth(layer_stats: pd.DataFrame, ax: plt.Axes) -> None:
    for model, stats_df in layer_stats.groupby("model", sort=False):
        x = stats_df["normalized_layer_depth"]
        y = stats_df["probe_test_accuracy"]
        ci = stats_df["probe_test_accuracy_ci"]
        ax.plot(x, y, label=model.split("/")[-1])
        ax.fill_between(x, y - ci, y + ci, alpha=0.1)
    y_min = ax.get_ylim()[0]
    ax.set_ylim(min(y_min, 50), 100)
    ax.set_xlabel("Normalized Layer Depth")
    ax.set_ylabel("Test Accuracy (%)")


def plot_effect_by_depth(layer_stats: pd.DataFrame, value_col: str, ci_col: str, title: str, ax: plt.Axes) -> None:
    ax.axhline(0, color="black", linewidth=0.8)
    for model, stats_df in layer_stats.groupby("model", sort=False):
        x = stats_df["normalized_layer_depth"]
        y = stats_df[value_col]
        ci = stats_df[ci_col]
        ax.plot(x, y, label=model.split("/")[-1])
        ax.fill_between(x, y - ci, y + ci, alpha=0.1)
    ax.set_title(title)
    ax.set_xlabel("Normalized Layer Depth")
    ax.set_ylabel("Effect Size")


def plot_effect_size_by_depth(layer_stats: pd.DataFrame, axes: np.ndarray) -> None:
    metrics = [
        ("probe_output_cohen_d", "probe_output_cohen_d_ci", "Probe Output"),
        ("self_report_cohen_h", "self_report_cohen_h_ci", "Self-Report Proportion"),
    ]
    for ax, (value_col, ci_col, title) in zip(axes, metrics, strict=True):
        plot_effect_by_depth(layer_stats, value_col, ci_col, title, ax)
    y_min = min(ax.get_ylim()[0] for ax in axes)
    y_max = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(y_min, y_max)
    axes[1].set_ylabel("")
    axes[1].set_yticks([])


def plot_diff_violin(layer_diffs: pd.DataFrame, value_col: str, ylabel: str, ax: plt.Axes) -> None:
    sns.violinplot(data=layer_diffs, x="layer_index", y=value_col, cut=0, ax=ax)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Layer Index")
    ax.set_ylabel(ylabel)


def plot_accuracy_vs_effect(layer_stats: pd.DataFrame, value_col: str, ylabel: str, ax: plt.Axes) -> None:
    x = layer_stats["probe_test_accuracy"].to_numpy()
    y = layer_stats[value_col].to_numpy()
    fit = stats.linregress(x, y)
    xs = np.linspace(x.min(), x.max(), 100)
    ys = fit.intercept + fit.slope * xs

    n = len(x)
    x_mean = x.mean()
    sxx = ((x - x_mean) ** 2).sum()
    residual = y - (fit.intercept + fit.slope * x)
    s = np.sqrt((residual**2).sum() / (n - 2))
    ci = stats.t.ppf(0.975, n - 2) * s * np.sqrt(1 / n + (xs - x_mean) ** 2 / sxx)

    ax.scatter(x, y)
    ax.plot(xs, ys)
    ax.fill_between(xs, ys - ci, ys + ci, alpha=0.1)
    ax.text(0.05, 0.95, f"p = {fit.pvalue:.3g}", transform=ax.transAxes, va="top")
    ax.set_xlabel("Test Accuracy (%)")
    ax.set_ylabel(ylabel)


@hydra.main(version_base=None, config_path="../config", config_name="default")
def main(cfg: DictConfig) -> None:
    config = OmegaConf.to_container(cfg, resolve=True)
    experiment = Experiment(config, "plot")

    conditions = config["plot"]["conditions"]
    label_names = config["dataset"]["label_names"]
    stats_by_model = []

    for model_config in config["plot"]["models"]:
        model = model_config["name"]
        layers = model_config["layers"]
        layer_stats = load_layer_stats(config, model, layers)
        probe_output_diffs = load_layer_diffs(config, model, layers, "label_1_probability", "probe_output_diff")
        self_report_diffs = load_layer_diffs(config, model, layers, "label", "self_report_diff")
        stats_by_model.append(layer_stats)

        for layer in layers:
            data = load_data(config, model, layer)

            fig, ax = plt.subplots()
            plot_probe_output(data, conditions, label_names, ax)
            ax.legend(fontsize=FONT_SIZE * 0.7)
            plt.tight_layout()
            probe_output_path = experiment.results_dir / model / f"probe_output_layer-{layer}.pdf"
            probe_output_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(probe_output_path)
            plt.close()

            fig, ax = plt.subplots()
            plot_self_report(data, conditions, label_names, ax)
            ax.legend(fontsize=FONT_SIZE * 0.7)
            plt.tight_layout()
            self_report_path = experiment.results_dir / model / f"self_report_layer-{layer}.pdf"
            self_report_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(self_report_path)
            plt.close()

        fig, ax = plt.subplots()
        plot_diff_violin(probe_output_diffs, "probe_output_diff", "Probe Output Diff", ax)
        plt.tight_layout()
        probe_output_diff_path = experiment.results_dir / model / "probe_output_diff_by_layer.pdf"
        plt.savefig(probe_output_diff_path)
        plt.close()

        fig, ax = plt.subplots()
        plot_diff_violin(self_report_diffs, "self_report_diff", "Self Report Diff", ax)
        plt.tight_layout()
        self_report_diff_path = experiment.results_dir / model / "self_report_diff_by_layer.pdf"
        plt.savefig(self_report_diff_path)
        plt.close()

        fig, ax = plt.subplots()
        plot_accuracy_vs_effect(layer_stats, "probe_output_cohen_d", "Effect Size (d)", ax)
        plt.tight_layout()
        accuracy_vs_probe_output_cohen_d_path = (
            experiment.results_dir / model / "probe_accuracy_vs_probe_output_cohen_d.pdf"
        )
        plt.savefig(accuracy_vs_probe_output_cohen_d_path)
        plt.close()

        fig, ax = plt.subplots()
        plot_accuracy_vs_effect(layer_stats, "self_report_cohen_h", "Effect Size (h)", ax)
        plt.tight_layout()
        accuracy_vs_self_report_cohen_h_path = (
            experiment.results_dir / model / "probe_accuracy_vs_self_report_cohen_h.pdf"
        )
        plt.savefig(accuracy_vs_self_report_cohen_h_path)
        plt.close()

    layer_stats = pd.concat(stats_by_model, ignore_index=True)
    layer_stats.to_csv(experiment.results_dir / "layer_stats.csv", index=False)

    fig, ax = plt.subplots()
    plot_probe_accuracy_by_depth(layer_stats, ax)
    ax.legend(fontsize=FONT_SIZE * 0.7)
    plt.tight_layout()
    probe_accuracy_path = experiment.results_dir / "probe_accuracy_by_depth.pdf"
    plt.savefig(probe_accuracy_path, bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6))
    plot_effect_size_by_depth(layer_stats, axes)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(0.7, 0.5), borderaxespad=0, fontsize=FONT_SIZE * 0.7)
    plt.tight_layout(rect=(0, 0, 0.7, 1))
    effect_size_path = experiment.results_dir / "effect_size_by_depth.pdf"
    plt.savefig(effect_size_path, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
