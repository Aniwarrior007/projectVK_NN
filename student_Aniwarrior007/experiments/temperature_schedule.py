"""Контролируемая оценка fixed/dynamic τ через общий двухэтапный pipeline.

Идею Dynamic Temperature уже исследует Крылов Евгений. Здесь Кудряшов Герман
добавляет парное сравнение с linear evaluation, журналами и одинаковым split;
тренировочные циклы из части Евгения не копируются.
"""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev

from supcon.checkpoint import write_json
from supcon.experiment import TrainConfig, make_config, run_experiment


def run_temperature_comparison(config: TrainConfig, seeds=(42,)):
    """Fixed 0.1 против cosine 0.5→0.07; выбор условий — по validation.

    Все финальные test-метрики сохраняются для описания заранее заданных
    условий, но не используются для выбора победителя или гиперпараметров.
    """
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be nonempty and contain no duplicates")
    if any(not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("seeds must be integers in [0,2**32)")
    if config.method != "supcon_out":
        raise ValueError("temperature comparison uses supcon_out")
    config.validate()
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    runs, pairs = [], []
    for seed in seeds:
        results = {}
        for condition, start, end in (("fixed", 0.1, None), ("dynamic", 0.5, 0.07)):
            run_config = replace(config, seed=seed, split_seed=seed, temperature=start,
                                 temperature_end=end,
                                 output_dir=str(output / f"seed_{seed}" / condition))
            result = run_experiment(run_config)
            results[condition] = result
            runs.append({"condition": condition, **result})
        fixed, dynamic = results["fixed"], results["dynamic"]
        checks = {
            "same_split": fixed["split_sha256"] == dynamic["split_sha256"],
            "same_initial_encoder": fixed["initial_encoder_sha256"] == dynamic["initial_encoder_sha256"],
            "same_epochs_by_stage": fixed["budget"]["epochs_by_stage"] == dynamic["budget"]["epochs_by_stage"],
            "same_encoder_forward_views": fixed["budget"]["encoder_train_views"] == dynamic["budget"]["encoder_train_views"],
            "same_trainable_encoder_views": fixed["budget"]["trainable_encoder_views"] == dynamic["budget"]["trainable_encoder_views"],
        }
        if not all(checks.values()):
            raise RuntimeError(f"Paired comparison conditions differ for seed {seed}: {checks}")
        pairs.append({"seed": seed, **checks,
                      "validation_accuracy_delta_dynamic_minus_fixed":
                          dynamic["best_validation_accuracy"] - fixed["best_validation_accuracy"]})
    validation = {}
    for condition in ("fixed", "dynamic"):
        values = [run["best_validation_accuracy"] for run in runs if run["condition"] == condition]
        validation[condition] = {"mean_accuracy": mean(values),
                                 "sample_std_accuracy": stdev(values) if len(values) > 1 else None,
                                 "n_seeds": len(values)}
    summary = {
        "experiment": "temperature_schedule", "mode": config.mode,
        "data_source": "synthetic_noise" if config.mode == "smoke" else config.dataset,
        "conditions": {"fixed": {"temperature": 0.1, "temperature_end": None},
                       "dynamic": {"temperature": 0.5, "temperature_end": 0.07}},
        "primary_metric": "best_validation_accuracy", "validation_summary": validation,
        "paired_checks": pairs, "runs": runs,
        "loss_note": "Training losses use different tau and are not directly comparable as representation quality.",
        "test_note": "Final test metrics describe predefined conditions; they are not used to select a condition.",
        "schedule_note": "Cosine is applied before each pretrain epoch; one pretrain epoch uses only the start temperature.",
    }
    write_json(output / "comparison.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="SupCon fixed/dynamic temperature with linear evaluation")
    parser.add_argument("--mode", choices=("smoke", "quick", "full"), default="smoke")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps", "auto"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output-dir", default="outputs/temperature_schedule")
    for name in ("pretrain_epochs", "linear_epochs", "batch_size"):
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    args = vars(parser.parse_args(argv))
    seeds = args.pop("seeds")
    mode = args.pop("mode")
    overrides = {name: value for name, value in args.items() if value is not None}
    try:
        summary = run_temperature_comparison(make_config(mode, method="supcon_out", **overrides), seeds)
    except (ValueError, RuntimeError, FileExistsError) as error:
        parser.exit(1, f"Ошибка: {error}\n")
    print("Validation accuracy (mean):")
    for condition, row in summary["validation_summary"].items():
        print(f"  {condition}: {row['mean_accuracy']:.6f}")
    print("Результаты:", overrides["output_dir"])


if __name__ == "__main__":
    main()
