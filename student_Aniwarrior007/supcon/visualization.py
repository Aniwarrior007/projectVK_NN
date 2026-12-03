"""График парных экспериментов; каждая точка соответствует реальному запуску."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_comparison(results, path):
    if not results:
        raise ValueError("No measured results to plot")
    labels = [str(row.get("sampling", row.get("variant", row["method"]))) for row in results]
    conditions = list(dict.fromkeys(labels))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for index, condition in enumerate(conditions):
        rows = [row for label, row in zip(labels, results) if label == condition]
        offsets = [0.0] if len(rows) == 1 else [0.12 * (i / (len(rows) - 1) - 0.5) for i in range(len(rows))]
        for axis, values in (
            (axes[0], [row["best_validation_accuracy"] for row in rows]),
            (axes[1], [row["budget"]["seconds"] for row in rows]),
        ):
            axis.scatter([index + offset for offset in offsets], values)
            for position, (offset, value, row) in enumerate(zip(offsets, values, rows)):
                axis.annotate(f"seed {row['seed']}", (index + offset, value),
                              xytext=(3, 5 if position % 2 == 0 else -14),
                              textcoords="offset points", fontsize=8)
    axes[0].set_ylabel("Accuracy на validation")
    axes[0].set_ylim(-0.02, 1.08)
    axes[1].set_ylabel("Время тренировочных циклов, с")
    axes[1].margins(y=0.15)
    for axis in axes:
        axis.set_xticks(range(len(conditions)), conditions)
        axis.grid(axis="y", alpha=0.25)
        axis.set_xlim(-0.5, len(conditions) - 0.5)
    fig.suptitle(f"Состав батча — {results[0].get('data_source', 'unknown')}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
