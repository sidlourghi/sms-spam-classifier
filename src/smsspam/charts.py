"""All report figures. Ham is blue and spam is orange wherever classes are compared."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import ArrayLike
from sklearn.metrics import precision_recall_curve

from smsspam.config import MIN_PRECISION

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, GREY, LIGHT_GREY = "#191919", "#666666", "#b3b3b3"
WORDS_SHOWN = 10
SPAM_NAMES = {"inbox_spam": "one inbox", "gateway": "SMS gateways"}
HAM_NAMES = {
    "exais_people": "people,\nNigeria",
    "exais_services": "services,\nNigeria",
    "authors_services": "services,\nLithuania",
}


def _save(figure: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_pr_curves(finalists: list[dict], labels: ArrayLike, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for row, colour in zip(finalists, (BLUE, ORANGE, AQUA), strict=True):
        precision, recall, _ = precision_recall_curve(labels, row["scores"])
        name = f"{row['model'].replace('_', ' ')} (PR-AUC {row['pr_auc']:.3f})"
        axis.plot(recall, precision, color=colour, linewidth=2, label=name)
    axis.axhline(MIN_PRECISION, color=GREY, linewidth=1, linestyle="--")
    axis.text(0.02, MIN_PRECISION - 0.012, f"precision {MIN_PRECISION}", color=GREY)
    axis.set(xlabel="spam recall", ylabel="spam precision", xlim=(0, 1.01), ylim=(0.7, 1.01))
    axis.set_title("Validation precision-recall")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="lower left")
    _save(figure, path)


def plot_confusion(result: dict, path: Path) -> None:
    counts = np.array([[result["tn"], result["fp"]], [result["fn"], result["tp"]]])
    shares = counts / counts.sum(axis=1, keepdims=True)
    figure, axis = plt.subplots(figsize=(4.5, 4))
    axis.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for (row, column), count in np.ndenumerate(counts):
        share = shares[row, column]
        colour = "white" if share > 0.5 else INK
        axis.text(column, row, f"{count:,}\n{share:.1%}", ha="center", va="center", color=colour)
    axis.set_xticks([0, 1], ["ham", "spam"])
    axis.set_yticks([0, 1], ["ham", "spam"])
    axis.set(xlabel="predicted", ylabel="actual", title="Test confusion matrix")
    _save(figure, path)


def plot_evasion(results: dict, path: Path) -> None:
    names, total = list(results["all_words"]), results["spam_messages"]
    positions = np.arange(len(names))
    figure, axis = plt.subplots(figsize=(8, 4))
    for offset, scope, name, colour in (
        (-0.2, "trigger_words", "trigger words only", BLUE),
        (0.2, "all_words", "every word", ORANGE),
    ):
        values = [100 * results[scope][disguise] / total for disguise in names]
        bars = axis.bar(positions + offset, values, width=0.38, color=colour, label=name)
        axis.bar_label(bars, fmt="{:.0f}%", padding=2)
    original = 100 * results["original"] / total
    line = f"unaltered ({original:.0f}%)"
    axis.axhline(original, color=GREY, linestyle="--", linewidth=1, label=line)
    axis.set_xticks(positions, [name.replace("_", " ") for name in names])
    axis.set(ylabel="test spam caught (%)", ylim=(0, 115), title="Effect of disguising words")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncols=3, loc="upper center")
    _save(figure, path)


def plot_top_words(words: dict[str, list[dict]], path: Path) -> None:
    """Mean contribution to the score of the strongest words on each side."""
    figure, axes = plt.subplots(1, 2, figsize=(8, 4), sharex=True)
    for axis, side, colour in zip(axes, ("spam", "ham"), (ORANGE, BLUE), strict=True):
        rows = words[side][:WORDS_SHOWN][::-1]
        sizes = [abs(row["mean_contribution"]) for row in rows]
        positions = np.arange(len(rows))
        bars = axis.barh(positions, sizes, color=colour, height=0.7)
        axis.bar_label(bars, fmt="{:.2f}", padding=2)
        axis.set_yticks(positions, [row["word"] for row in rows])
        axis.set_title(f"towards {side}", loc="left")
        axis.set_xlabel("mean size of contribution")
        axis.spines[["top", "right"]].set_visible(False)
        axis.margins(x=0.15)
    _save(figure, path)


def plot_seen_and_unseen(report: dict, path: Path) -> None:
    """Share marked as spam when a source was, and was not, in the training data."""
    series = (
        ("current model", report["held_out_origins"]["current"], LIGHT_GREY),
        ("retrained, source seen in training", report["second_look"]["ordinary_split"], AQUA),
        ("retrained, source not seen", report["held_out_origins"]["newer"], BLUE),
    )
    panels = (
        ("Spam caught (higher is better)", SPAM_NAMES),
        ("Genuine messages marked as spam (lower is better)", HAM_NAMES),
    )
    figure, axes = plt.subplots(
        1, 2, figsize=(9, 4.2), sharey=True, width_ratios=[len(names) for _, names in panels]
    )
    for axis, (title, names) in zip(axes, panels, strict=True):
        positions = np.arange(len(names))
        for number, (label, results, colour) in enumerate(series):
            values = [100 * results[source]["share"] for source in names]
            bars = axis.bar(
                positions + 0.28 * (number - 1), values, width=0.26, color=colour, label=label
            )
            axis.bar_label(bars, fmt="{:.0f}%", padding=2, color=INK)
        axis.set_xticks(positions, names.values())
        axis.set_title(title, loc="left", fontsize=11)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set(ylabel="marked as spam (%)", ylim=(0, 105))
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, ncols=3, loc="lower center")
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
