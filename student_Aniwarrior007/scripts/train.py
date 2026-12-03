"""CLI четырёх методов: python -m scripts.train --help."""

import argparse
import json
from pathlib import Path

from supcon.checkpoint import load_checkpoint
from supcon.experiment import METHODS, make_config, run_comparison, run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="CE / SimCLR / SupCon out / SupCon in",
                                     argument_default=argparse.SUPPRESS)
    parser.add_argument("--method", choices=[*METHODS, "all"])
    parser.add_argument("--mode", choices=["smoke", "quick", "full"])
    parser.add_argument("--dataset", choices=["cifar10", "cifar100"])
    parser.add_argument("--backbone", choices=["resnet18", "resnet50"])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--batch-sampling", choices=["random", "balanced"])
    parser.add_argument("--normalize-encoder", action=argparse.BooleanOptionalAction)
    for name in ("output_dir", "data_dir"):
        parser.add_argument("--" + name.replace("_", "-"))
    for name in ("seed", "split_seed", "batch_size", "num_workers", "num_threads", "pretrain_epochs",
                 "linear_epochs", "ce_epochs", "train_samples", "validation_samples", "test_samples",
                 "samples_per_class"):
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    for name in ("learning_rate", "linear_learning_rate", "momentum", "weight_decay", "temperature",
                 "warmup_epochs", "min_lr_ratio", "validation_fraction", "temperature_end"):
        parser.add_argument("--" + name.replace("_", "-"), type=float)
    parser.add_argument("--download", action=argparse.BooleanOptionalAction)
    parser.add_argument("--config", help="JSON с полными или частичными настройками")
    parser.add_argument("--resume", help="last.pt / pretrain.pt; настройки берутся из checkpoint")
    parser.add_argument("--stop-after-epochs", type=int, help="Остановить после N эпох вызова, сохранив расписание")
    options = vars(parser.parse_args())
    resume = options.pop("resume", None)
    config_path = options.pop("config", None)
    stop_after = options.pop("stop_after_epochs", None)
    if resume and config_path:
        parser.error("--resume and --config cannot be combined")
    base = load_checkpoint(resume)["config"] if resume else (
        json.loads(Path(config_path).read_text()) if config_path else {})
    base.update(options)
    mode = base.pop("mode", "smoke")
    method = base.pop("method", "supcon_out")
    if method == "all" and (resume or stop_after):
        parser.error("resume/stop-after-epochs operate on one method at a time")
    try:
        config = make_config(mode, method="supcon_out" if method == "all" else method, **base)
        result = run_comparison(config) if method == "all" else run_experiment(
            config, resume=resume, stop_after_epochs=stop_after)
    except (ValueError, TypeError, FileExistsError, RuntimeError) as error:
        parser.exit(1, f"Ошибка: {error}\n")
    rows = result.get("results", [result])
    for row in rows:
        if row["status"] == "complete":
            print(f"{row['method']}: test accuracy={row['test']['accuracy']:.6f}, macro F1={row['test']['macro_f1']:.6f}")
        else:
            print(row)
    print("Результаты:", config.output_dir)


if __name__ == "__main__":
    main()
