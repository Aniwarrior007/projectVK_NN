"""Случайные и P×K-батчи: меняем состав батча при фиксированном размере."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

from supcon.checkpoint import write_json
from supcon.experiment import make_config, run_experiment
from supcon.visualization import plot_comparison


def run_batch_composition(config, seeds, samples_per_class):
    if config.method not in ("supcon_out", "supcon_in"):
        raise ValueError("Compare batch composition for SupCon, which uses class labels")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide distinct seeds")
    output = Path(config.output_dir)
    results = []
    for seed in seeds:
        for sampling in ("random", "balanced"):
            run = replace(config, seed=seed, batch_sampling=sampling,
                          samples_per_class=samples_per_class,
                          output_dir=str(output / f"seed_{seed}" / sampling))
            run.validate()
            if sampling == "random":
                replace(run, batch_sampling="balanced").validate()
            result = run_experiment(run)
            results.append({"sampling": sampling, "seed": seed, **result})
    paired_checks = []
    for seed in seeds:
        random, balanced = [result for result in results if result["seed"] == seed]
        paired_checks.append({"seed": seed,
            "same_split": random["split_sha256"] == balanced["split_sha256"],
            "same_initial_encoder": random["initial_encoder_sha256"] == balanced["initial_encoder_sha256"],
            "same_forward_views": random["budget"]["encoder_train_views"] == balanced["budget"]["encoder_train_views"]})
    summary = {"question": "Как состав батча влияет на признаки SupCon при фиксированном batch_size?",
        "results": results, "paired_checks": paired_checks, "selection_metric": "best_validation_accuracy",
        "budget_note": "P×K не повторяет индексы внутри эпохи, но может отбросить остатки. Сравните фактические views и шаги.",
        "interpretation": "Синтетический smoke проверяет исполнение; выводы о качестве требуют CIFAR и нескольких seed."}
    write_json(output / "comparison.json", summary)
    rows = [{"seed": row["seed"], "sampling": row["sampling"],
        "validation_accuracy": row["best_validation_accuracy"], "test_accuracy": row["test"]["accuracy"],
        "macro_f1": row["test"]["macro_f1"], "encoder_forward_views": row["budget"]["encoder_train_views"],
        "trainable_encoder_views": row["budget"]["trainable_encoder_views"],
        "optimizer_steps": row["budget"]["optimizer_steps"]} for row in results]
    with (output / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_comparison(results, output / "comparison.png")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "quick", "full"), default="smoke")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--method", choices=("supcon_out", "supcon_in"), default="supcon_out")
    parser.add_argument("--output-dir", default="outputs/batch_composition")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--data-dir", default="data")
    for name in ("batch_size", "samples_per_class", "pretrain_epochs", "linear_epochs",
                 "train_samples", "validation_samples", "test_samples", "num_threads"):
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    args = vars(parser.parse_args(argv))
    seeds, mode = args.pop("seeds"), args.pop("mode")
    group_size = args.pop("samples_per_class")
    group_size = (2 if mode == "smoke" else 10) if group_size is None else group_size
    overrides = {name: value for name, value in args.items() if value is not None}
    overrides.setdefault("batch_size", 10 if mode == "smoke" else 100)
    config = make_config(mode, **overrides)
    summary = run_batch_composition(config, seeds, group_size)
    print("Сохранено:", Path(config.output_dir) / "comparison.json")
    print("Парные проверки:", summary["paired_checks"])


if __name__ == "__main__":
    main()
