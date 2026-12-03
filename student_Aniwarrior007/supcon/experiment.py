"""Простой оркестратор четырёх методов, двух стадий и воспроизводимого resume."""

from collections import OrderedDict
from dataclasses import asdict, dataclass, replace
import csv
import hashlib
import math
from pathlib import Path
import platform
import shutil
import sys

import numpy as np
from PIL import Image
import sklearn
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torchvision

from .checkpoint import capture_rng, cpu_state, load_checkpoint, restore_rng, save_checkpoint, write_json
from .data import (CIFAR_STATS, TransformedSubset, build_loaders, build_transforms,
                   seed_everything, seed_worker, stratified_split)
from .evaluation import evaluate_classifier
from .losses import SimCLRLoss, SupConInLoss, SupConLoss
from .models import Encoder, LinearClassifier, SupConModel
from .training import (build_optimizer_scheduler, select_device, train_ce_epoch,
                       train_linear_epoch, train_supcon_epoch)

METHODS = ("ce", "simclr", "supcon_out", "supcon_in")


@dataclass
class TrainConfig:
    method: str = "supcon_out"
    mode: str = "smoke"
    dataset: str = "cifar10"
    backbone: str = "resnet18"
    normalize_encoder: bool = True
    batch_sampling: str = "random"
    samples_per_class: int = 10
    device: str = "auto"
    output_dir: str = "outputs/run"
    data_dir: str = "data"
    download: bool = False
    seed: int = 42
    split_seed: int = 42
    batch_size: int = 10
    num_workers: int = 0
    num_threads: int = 1
    pretrain_epochs: int = 1
    linear_epochs: int = 1
    ce_epochs: int | None = None
    learning_rate: float = 0.05
    linear_learning_rate: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 1e-4
    temperature: float = 0.1
    temperature_end: float | None = None
    warmup_epochs: float = 0.25
    min_lr_ratio: float = 0.01
    validation_fraction: float = 0.1
    train_samples: int | None = None
    validation_samples: int | None = None
    test_samples: int | None = None

    @property
    def resolved_ce_epochs(self):
        return self.ce_epochs if self.ce_epochs is not None else 2 * self.pretrain_epochs + self.linear_epochs

    def validate(self):
        if self.method not in METHODS or self.mode not in ("smoke", "quick", "full"):
            raise ValueError("Unknown method/mode")
        if self.dataset not in CIFAR_STATS or self.backbone not in ("resnet18", "resnet50"):
            raise ValueError("Unknown dataset/backbone")
        if self.mode == "quick" and self.dataset != "cifar10":
            raise ValueError("quick mode uses CIFAR-10; use full for CIFAR-100")
        if not isinstance(self.normalize_encoder, bool):
            raise ValueError("normalize_encoder must be bool")
        if self.batch_sampling not in ("random", "balanced"):
            raise ValueError("batch_sampling must be random/balanced")
        for name in ("batch_size", "pretrain_epochs", "linear_epochs", "num_threads", "samples_per_class"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("ce_epochs", "train_samples", "validation_samples", "test_samples"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 1):
                raise ValueError(f"{name} must be a positive integer or None")
        if self.batch_sampling == "balanced":
            if self.method not in ("supcon_out", "supcon_in"):
                raise ValueError("balanced sampling uses class labels and is supported only for SupCon")
            if self.batch_size % self.samples_per_class or self.batch_size // self.samples_per_class < 2:
                raise ValueError("balanced batches require at least two classes and batch_size divisible by samples_per_class")
        if not isinstance(self.num_workers, int) or isinstance(self.num_workers, bool) or self.num_workers < 0:
            raise ValueError("num_workers must be a nonnegative integer")
        for name in ("seed", "split_seed"):
            value = getattr(self, name)
            if not isinstance(value, int) or not 0 <= value < 2**32:
                raise ValueError(f"{name} must be in [0,2**32)")
        for name in ("learning_rate", "linear_learning_rate", "temperature"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if self.temperature_end is not None:
            if self.method not in ("supcon_out", "supcon_in"):
                raise ValueError("temperature_end is supported only for SupCon")
            if not math.isfinite(self.temperature_end) or self.temperature_end <= 0:
                raise ValueError("temperature_end must be positive and finite")
        for name in ("weight_decay", "warmup_epochs"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative and finite")
        if not 0 <= self.momentum < 1 or not 0 <= self.min_lr_ratio <= 1:
            raise ValueError("Invalid momentum/min_lr_ratio")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be between 0 and 1")


def make_config(mode="smoke", **overrides):
    presets = {
        "smoke": {},
        "quick": dict(batch_size=128, pretrain_epochs=2, linear_epochs=1,
                      train_samples=5000, validation_samples=1000, warmup_epochs=1.0),
        "full": dict(batch_size=128, pretrain_epochs=200, linear_epochs=100, warmup_epochs=10.0),
    }
    if mode not in presets:
        raise ValueError("Unknown mode")
    return TrainConfig(**(dict(mode=mode) | presets[mode] | overrides))


class SyntheticImages(Dataset):
    """RGB-шум, воспроизводимый по индексу: только проверка pipeline.

    Индивидуальный RNG по индексу не меняет RNG аугментаций; test имеет другой offset.
    """
    def __init__(self, size, num_classes, offset=0, transform=None):
        self.targets = [index % num_classes for index in range(size)]
        self.offset = offset
        self.transform = transform

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        pixels = np.random.default_rng(index + self.offset).integers(0, 256, (32, 32, 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
        return (self.transform(image) if self.transform else image), self.targets[index]


def _subset_indices(indices, targets, size, seed):
    if size is None or size == len(indices):
        return list(indices)
    if size > len(indices):
        raise ValueError("Requested subset is larger than available split")
    selected, _ = train_test_split(indices, train_size=size, random_state=seed,
                                    stratify=np.asarray(targets)[indices])
    return list(selected)


def prepare_data(config):
    """Общие индексы и отдельные train-loaders для двух стадий; test не читается."""
    classes = CIFAR_STATS[config.dataset]["num_classes"]
    if config.mode == "smoke":
        train_size = config.train_samples or 2 * classes
        val_size = config.validation_samples or classes
        base = SyntheticImages(train_size + val_size, classes)
        train_indices, val_indices = stratified_split(base.targets, val_size / len(base), config.split_seed)
        test = SyntheticImages(config.test_samples or classes, classes, offset=1_000_000,
                                transform=build_transforms("eval", config.dataset))
    else:
        initial = build_loaders(config.dataset, config.data_dir, config.batch_size,
                                config.split_seed, config.num_workers, stage="classification",
                                validation_fraction=config.validation_fraction, download=config.download)
        base, test = initial.train.dataset.dataset, initial.test.dataset
        train_indices = _subset_indices(initial.train_indices, base.targets, config.train_samples, config.split_seed)
        val_indices = _subset_indices(initial.validation_indices, base.targets, config.validation_samples,
                                       (config.split_seed + 1) % 2**32)
        if config.test_samples is not None:
            indices = _subset_indices(list(range(len(test))), test.targets, config.test_samples,
                                        (config.split_seed + 2) % 2**32)
            # test уже имеет eval-transform; Subset сохраняет порядок выбранных индексов.
            test = torch.utils.data.Subset(test, indices)
    datasets = {
        "contrastive": TransformedSubset(base, train_indices, build_transforms("contrastive", config.dataset)),
        "classification": TransformedSubset(base, train_indices, build_transforms("classification", config.dataset)),
        "validation": TransformedSubset(base, val_indices, build_transforms("eval", config.dataset)),
        "test": test,
    }
    loaders = {name: DataLoader(dataset, batch_size=config.batch_size,
                 shuffle=name in ("contrastive", "classification"), num_workers=config.num_workers,
                 worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(config.seed + offset),
                 pin_memory=False, drop_last=False)
               for offset, (name, dataset) in enumerate(datasets.items())}
    if config.batch_sampling == "balanced":
        from .samplers import BalancedClassBatchSampler

        generator = torch.Generator().manual_seed(config.seed)
        labels = [base.targets[index] for index in train_indices]
        sampler = BalancedClassBatchSampler(labels, config.batch_size, config.samples_per_class,
                                            generator=generator)
        loaders["contrastive"] = DataLoader(datasets["contrastive"], batch_sampler=sampler,
            num_workers=config.num_workers, worker_init_fn=seed_worker, generator=generator)
    split = {"source": "synthetic_noise" if config.mode == "smoke" else config.dataset,
             "split_seed": config.split_seed, "train_indices": train_indices,
             "validation_indices": val_indices,
             "test_indices": list(test.indices) if isinstance(test, torch.utils.data.Subset) else list(range(len(test)))}
    # Все значения — Python int: JSON и weights_only checkpoint не зависят от NumPy scalar types.
    for name in ("train_indices", "validation_indices", "test_indices"):
        split[name] = [int(index) for index in split[name]]
    return loaders, classes, split


def _fingerprint(value):
    import json
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _encoder_fingerprint(encoder):
    digest = hashlib.sha256()
    for name, tensor in encoder.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _write_csv(path, rows):
    if not rows:
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        # У старых checkpoint нет новых диагностических колонок.
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _classification_model(encoder, classes, *, frozen):
    if frozen:
        encoder.freeze()
    return nn.Sequential(OrderedDict(encoder=encoder, classifier=LinearClassifier(encoder.feature_dim, classes)))


def _check_resume(config, payload, output):
    """Разрешены только смена устройства и каталога, иначе меняется эксперимент."""
    if payload:
        if not {"split", "history", "optimizer", "scheduler", "rng", "completed_epochs"} <= payload.keys():
            raise ValueError("Resume requires a full last.pt/pretrain.pt, not inference-only best.pt")
        # Новые поля получают прежние defaults, поэтому старые checkpoints совместимы.
        old = asdict(TrainConfig(**payload["config"]))
        new = asdict(config)
        for field in ("output_dir", "device"):
            old.pop(field); new.pop(field)
        if old != new:
            raise ValueError("Resume config differs from checkpoint; schedule/data changes are forbidden")
    elif (output / "config.json").exists() or (output / "last.pt").exists():
        raise FileExistsError("Output already contains a run; use --resume or another output directory")


def _stage_optimizer(config, stage, epochs, model, loader):
    parameters = model.classifier.parameters() if stage == "linear" else model.parameters()
    learning_rate = config.linear_learning_rate if stage == "linear" else config.learning_rate
    return build_optimizer_scheduler(
        parameters, learning_rate=learning_rate, momentum=config.momentum,
        weight_decay=config.weight_decay, total_steps=epochs * len(loader),
        warmup_steps=math.ceil(config.warmup_epochs * len(loader)), min_lr_ratio=config.min_lr_ratio)


def _temperature_at_epoch(config, epoch, total_epochs):
    if config.temperature_end is None or total_epochs == 1:
        return config.temperature
    progress = epoch / (total_epochs - 1)
    return config.temperature_end + (config.temperature - config.temperature_end) * (1 + math.cos(math.pi * progress)) / 2


def _restore_stage(payload, model, optimizer, scheduler, device, loaders):
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    for state in optimizer.state.values():
        for name, value in state.items():
            if isinstance(value, torch.Tensor):
                state[name] = value.to(device)
    scheduler.load_state_dict(payload["scheduler"])
    restore_rng(payload["rng"], device, loaders)


def run_experiment(config: TrainConfig, *, resume=None, stop_after_epochs=None):
    """Обучение до конца или контролируемой остановки на границе эпохи.

    Resume не разрешает менять горизонт scheduler или данные. stop_after_epochs
    ограничивает число завершённых эпох текущего вызова, не меняя расписания.
    """
    config.validate()
    if stop_after_epochs is not None and stop_after_epochs < 1:
        raise ValueError("stop_after_epochs must be positive")
    device = select_device(config.device)
    torch.set_num_threads(config.num_threads)
    output = Path(config.output_dir)
    payload = load_checkpoint(resume) if resume else None
    _check_resume(config, payload, output)
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(config.seed)
    loaders, classes, split = prepare_data(config)
    if payload and payload["split"] != split:
        raise ValueError("Resume split differs from checkpoint")
    write_json(output / "config.json", asdict(config))
    write_json(output / "split.json", split)
    write_json(output / "environment.json", {"python": sys.version.split()[0],
               "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
               "numpy": np.__version__, "scikit_learn": sklearn.__version__,
               "platform": platform.platform(), "device": str(device), "num_threads": config.num_threads})
    history = payload["history"] if payload else []
    if history:
        _write_csv(output / "history.csv", history)
        write_json(output / "history.json", history)
    if payload and payload.get("status") == "complete":
        payload["config"] = asdict(config)
        save_checkpoint(output / "last.pt", payload)
        save_checkpoint(output / "best.pt", {"format_version": 1, "stage": payload["stage"],
                        "config": asdict(config), "model": payload["best_model"], "num_classes": classes})
        if "predictions" in payload:
            _write_csv(output / "predictions.csv", payload["predictions"])
        write_json(output / "metrics.json", payload["result"])
        return payload["result"]
    seed_everything(config.seed)  # одинаковая инициализация encoder, независимо от метода/data setup
    model = (_classification_model(Encoder(config.backbone, normalize_features=config.normalize_encoder),
                                   classes, frozen=False) if config.method == "ce" else
             SupConModel(config.backbone, normalize_encoder=config.normalize_encoder))
    initial_hash = _encoder_fingerprint(model.encoder)
    stages = [("ce", config.resolved_ce_epochs)] if config.method == "ce" else [
        ("pretrain", config.pretrain_epochs), ("linear", config.linear_epochs)]
    invocation_epochs = 0
    best_state, best_accuracy = None, -1.0
    criterion = {"simclr": SimCLRLoss, "supcon_out": SupConLoss, "supcon_in": SupConInLoss}.get(config.method)
    criterion = criterion(config.temperature, normalize=False) if criterion else None
    for stage, epochs in stages:
        if stage == "linear":
            # В модель стадии 2 регистрируются только encoder и classifier: head удалён.
            encoder = model.encoder
            del model
            model = _classification_model(encoder, classes, frozen=True)
        if payload and stage != payload["stage"]:
            if stage == "pretrain" and payload["stage"] == "linear":
                continue
        model = model.to(device)
        train_loader = loaders["contrastive" if stage == "pretrain" else "classification"]
        optimizer, scheduler = _stage_optimizer(config, stage, epochs, model, train_loader)
        start_epoch = 0
        best_state, best_accuracy = None, -1.0
        if payload and stage == payload["stage"]:
            _restore_stage(payload, model, optimizer, scheduler, device, loaders)
            start_epoch = payload["completed_epochs"]
            best_state, best_accuracy = payload["best_model"], payload["best_accuracy"]
            initial_hash = payload["initial_encoder_sha256"]
            payload = None
        for epoch in range(start_epoch, epochs):
            if stage == "pretrain":
                # Значение выводится из номера эпохи, поэтому resume продолжает то же расписание.
                criterion.temperature = _temperature_at_epoch(config, epoch, epochs)
                metrics = train_supcon_epoch(model, train_loader, criterion, optimizer, scheduler, device,
                                               supervised=config.method != "simclr")
                validation = None
            else:
                train_function = train_linear_epoch if stage == "linear" else train_ce_epoch
                metrics = train_function(model, train_loader, optimizer, scheduler, device)
                validation = evaluate_classifier(model, loaders["validation"], device, classes)
                if validation["accuracy"] > best_accuracy:
                    best_accuracy, best_state = validation["accuracy"], cpu_state(model)
            row = {"method": config.method, "stage": stage, "epoch": epoch + 1, **metrics,
                   "temperature": criterion.temperature if stage == "pretrain" else None,
                   "trainable_encoder_views": 0 if stage == "linear" else metrics["encoder_train_views"],
                   "val_loss": validation["loss"] if validation else None,
                   "val_accuracy": validation["accuracy"] if validation else None,
                   "val_macro_f1": validation["macro_f1"] if validation else None,
                   "validation_seconds": validation["seconds"] if validation else 0.0}
            history.append(row)
            checkpoint = {"format_version": 1, "status": "training", "config": asdict(config),
                "stage": stage, "completed_epochs": epoch + 1, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "rng": capture_rng(device, loaders), "history": history, "split": split,
                "best_model": best_state, "best_accuracy": best_accuracy,
                "initial_encoder_sha256": initial_hash}
            save_checkpoint(output / "last.pt", checkpoint)
            if stage == "pretrain" and epoch + 1 == epochs:
                shutil.copyfile(output / "last.pt", output / "pretrain.pt")
            _write_csv(output / "history.csv", history)
            write_json(output / "history.json", history)
            accuracy = "n/a" if metrics["train_accuracy"] is None else f"{metrics['train_accuracy']:.4f}"
            print(f"{config.method} {stage} {epoch+1}/{epochs}: loss={metrics['train_loss']:.6f}, accuracy={accuracy}", flush=True)
            invocation_epochs += 1
            if stop_after_epochs is not None and invocation_epochs >= stop_after_epochs:
                return {"status": "stopped", "checkpoint": str(output / "last.pt")}
        # Старый optimizer не должен удерживать projection head после перехода.
        del optimizer, scheduler
    # Даже если resume начался с последней эпохи, optimizer/state берём из last checkpoint.
    checkpoint = load_checkpoint(output / "last.pt") if (output / "last.pt").exists() else load_checkpoint(resume)
    if best_state is None:
        raise RuntimeError("No validation-selected classifier checkpoint")
    last_state = cpu_state(model)
    model.load_state_dict(best_state)
    final = evaluate_classifier(model, loaders["test"], device, classes, include_predictions=True)
    predictions = [{"target": target, "prediction": prediction} for target, prediction in zip(
        final.pop("targets"), final.pop("predictions"))]
    _write_csv(output / "predictions.csv", predictions)
    result = {"status": "complete", "method": config.method, "mode": config.mode, "dataset": config.dataset,
        "data_source": split["source"], "backbone": config.backbone, "device": str(device),
        "seed": config.seed, "split_sha256": _fingerprint(split), "initial_encoder_sha256": initial_hash,
        "best_validation_accuracy": best_accuracy, "test": final,
        "budget": {"epochs_by_stage": {stage: sum(row["stage"] == stage for row in history) for stage, _ in stages},
                   **{name: sum(row[name] for row in history) for name in (
                       "optimizer_steps", "encoder_train_views", "trainable_encoder_views", "seconds", "validation_seconds")}}}
    save_checkpoint(output / "best.pt", {"format_version": 1, "stage": stages[-1][0],
                    "config": asdict(config), "model": best_state, "num_classes": classes})
    model.load_state_dict(last_state)
    checkpoint.update(status="complete", result=result, config=asdict(config), predictions=predictions)
    save_checkpoint(output / "last.pt", checkpoint)
    write_json(output / "metrics.json", result)
    return result


def run_comparison(config: TrainConfig):
    """Четыре отдельных запуска с одинаковыми seed, split и архитектурой."""
    root = Path(config.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    results = [run_experiment(replace(config, method=method, output_dir=str(root / method))) for method in METHODS]
    summary = {"results": results,
               "same_split": len({row["split_sha256"] for row in results}) == 1,
               "same_initial_encoder": len({row["initial_encoder_sha256"] for row in results}) == 1,
               "matched_encoder_forward_views": len({row["budget"]["encoder_train_views"] for row in results}) == 1,
               "budget_note": "Matched views are a proxy, not equal FLOPs/time; linear-stage encoder is frozen."}
    write_json(root / "comparison.json", summary)
    _write_csv(root / "comparison.csv", [{"method": row["method"], "mode": row["mode"],
        "data_source": row["data_source"], "backbone": row["backbone"], "seed": row["seed"],
        "accuracy": row["test"]["accuracy"], "macro_f1": row["test"]["macro_f1"],
        **{stage + "_epochs": row["budget"]["epochs_by_stage"].get(stage, 0) for stage in ("ce", "pretrain", "linear")},
        **{name: value for name, value in row["budget"].items() if name != "epochs_by_stage"}}
        for row in results])
    return summary
