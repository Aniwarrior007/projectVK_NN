"""Одна эпоха обучения и SGD с warmup/cosine, без универсального Trainer."""

import math
import time

import torch
from torch import nn

from .losses import CrossEntropyLoss


def select_device(requested: str = "auto") -> torch.device:
    """Явный недоступный backend — ошибка, auto: CUDA -> MPS -> CPU."""
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    if requested not in ("cpu", "cuda", "mps"):
        raise ValueError("device must be auto/cpu/cuda/mps")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is not available")
    return torch.device(requested)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def build_optimizer_scheduler(
    parameters, *, learning_rate: float, momentum: float, weight_decay: float,
    total_steps: int, warmup_steps: int = 0, min_lr_ratio: float = 0.01,
):
    """LambdaLR меняет LR после каждого optimizer.step(), а не после эпохи.

    Warmup начинает с lr/warmup_steps; cosine заканчивается lr*min_lr_ratio.
    Для коротких стадий warmup ограничивается total_steps-1.
    """
    if total_steps < 1 or warmup_steps < 0:
        raise ValueError("total_steps must be positive; warmup_steps nonnegative")
    warmup_steps = min(warmup_steps, total_steps - 1)

    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps - 1))
        return min_lr_ratio + (1 - min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2

    optimizer = torch.optim.SGD(parameters, lr=learning_rate, momentum=momentum,
                                weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    return optimizer, scheduler


def _train_epoch(model, loader, optimizer, scheduler, device, *, criterion, contrastive, supervised=True):
    model.train()  # Encoder.freeze() сохраняет eval() frozen-энкодера и его BN.
    total_loss, correct, examples, views_count, steps = 0.0, 0, 0, 0, 0
    first_lr, last_lr = None, None
    positive_total, anchor_count = 0, 0
    positive_min, positive_max = None, None
    synchronize(device)
    start = time.perf_counter()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        batch_size = labels.shape[0]
        optimizer.zero_grad(set_to_none=True)
        if contrastive:
            # [B,V,3,32,32] -> [B*V,3,32,32] -> [B,V,128], sample-major.
            n_views = images.shape[1]
            projections = model(images.reshape(-1, 3, 32, 32)).reshape(batch_size, n_views, -1)
            loss = criterion(projections, labels) if supervised else criterion(projections)
            views_count += batch_size * n_views
            if supervised:
                _, inverse, counts = labels.unique(return_inverse=True, return_counts=True)
                positives = counts[inverse] * n_views - 1
            else:
                positives = torch.full_like(labels, n_views - 1)
            # Каждый исходный объект даёт V anchors с одинаковым числом позитивов.
            positive_total += int(positives.sum().item()) * n_views
            anchor_count += batch_size * n_views
            batch_min, batch_max = int(positives.min().item()), int(positives.max().item())
            positive_min = batch_min if positive_min is None else min(positive_min, batch_min)
            positive_max = batch_max if positive_max is None else max(positive_max, batch_max)
        else:
            logits = model(images)                       # [B,C]
            loss = criterion(logits, labels)
            correct += int((logits.argmax(1) == labels).sum().item())
            views_count += batch_size
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        last_lr = optimizer.param_groups[0]["lr"]
        first_lr = last_lr if first_lr is None else first_lr
        optimizer.step()
        scheduler.step()
        # Для V=2 среднее по anchors взвешивается эквивалентно весу B.
        total_loss += float(loss.item()) * batch_size
        examples += batch_size
        steps += 1
    if not examples:
        raise ValueError("Training loader is empty")
    synchronize(device)
    return {"train_loss": total_loss / examples,
            "train_accuracy": None if contrastive else correct / examples,
            "train_examples": examples, "encoder_train_views": views_count,
            "optimizer_steps": steps, "lr_first": first_lr, "lr_last": last_lr,
            "seconds": time.perf_counter() - start,
            "positive_count_mean": positive_total / anchor_count if anchor_count else None,
            "positive_count_min": positive_min, "positive_count_max": positive_max}


def train_supcon_epoch(model, loader, criterion, optimizer, scheduler, device, *, supervised=True):
    """SimCLR: supervised=False; SupCon out/in используют метки классов."""
    return _train_epoch(model, loader, optimizer, scheduler, device, criterion=criterion,
                        contrastive=True, supervised=supervised)


def train_ce_epoch(model, loader, optimizer, scheduler, device):
    """Сквозной CE: encoder и classifier входят в optimizer."""
    return _train_epoch(model, loader, optimizer, scheduler, device,
                        criterion=CrossEntropyLoss(), contrastive=False)


def train_linear_epoch(model, loader, optimizer, scheduler, device):
    """Тот же CE-цикл, но optimizer содержит только classifier."""
    if model.encoder.training or any(p.requires_grad for p in model.encoder.parameters()):
        raise ValueError("Linear stage requires a frozen eval-mode encoder")
    return train_ce_epoch(model, loader, optimizer, scheduler, device)
