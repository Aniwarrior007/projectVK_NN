"""Независимый учебный расчёт с циклами, а не быстрый тренировочный код.

Здесь нет импорта losses.py, общей функции масок или матричного произведения.
Оставляем autograd, чтобы сравнивать не только значения, но и градиенты.
Для простоты эталон поддерживает float32/float64 и входы умеренного масштаба.
"""

import math

import torch
from torch import Tensor


def contrastive_loss_reference(
    features: Tensor, labels: Tensor | None = None, *, temperature: float = 0.1,
    formulation: str = "out", reduction: str = "mean", no_positive: str = "error",
    normalize: bool = True,
) -> Tensor:
    """Прямой расчёт формул (1)/(2)/(3) через список views и цикл anchors.

    [B, V, D] -> список M=B*V векторов [D] -> список M скаляров.
    Без меток и при V=2 out/in совпадают с формулой (1).
    """
    if features.ndim != 3 or any(size < 1 for size in features.shape):
        raise ValueError("features must have nonempty shape [B, V, D]")
    if features.dtype not in (torch.float32, torch.float64) or not torch.isfinite(features).all():
        raise ValueError("reference expects finite float32/float64 features")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if formulation not in ("out", "in") or reduction not in ("mean", "sum", "none"):
        raise ValueError("unknown formulation or reduction")
    if no_positive not in ("error", "skip"):
        raise ValueError("unknown no_positive policy")
    batch_size, n_views, _ = features.shape
    if labels is not None and (labels.ndim != 1 or labels.shape[0] != batch_size):
        raise ValueError("labels must have shape [B]")

    vectors, identities = [], []
    for sample in range(batch_size):
        for view in range(n_views):
            vector = features[sample, view]              # [D]
            if normalize:
                # ||v|| = sqrt(sum(v_d**2)); vector_norm также задаёт конечный
                # backward в нуле, где буквальный sqrt дал бы бесконечную производную.
                norm = torch.linalg.vector_norm(vector)  # scalar
                vector = vector / norm.clamp_min(1e-12)  # [D]
            vectors.append(vector)
            identities.append(sample if labels is None else int(labels[sample]))

    per_anchor, valid_losses = [], []
    for anchor in range(len(vectors)):
        positive_indices = [other for other in range(len(vectors))
                            if other != anchor and identities[other] == identities[anchor]]
        if not positive_indices:
            if no_positive == "error":
                raise ValueError("anchor has no positive examples")
            per_anchor.append(features.reshape(-1)[0] * 0.0)
            continue
        # Список скалярных сходств со всеми другими точками, ВКЛЮЧАЯ позитивы.
        scores = {}
        for other in range(len(vectors)):
            if other != anchor:
                scores[other] = torch.sum(vectors[anchor] * vectors[other]) / temperature
        log_denominator = torch.logsumexp(torch.stack(list(scores.values())), dim=0)
        if formulation == "out":
            terms = [-(scores[positive] - log_denominator) for positive in positive_indices]
            loss = torch.stack(terms).mean()             # scalar, (2), либо (1)
        else:
            positive_scores = torch.stack([scores[positive] for positive in positive_indices])
            loss = log_denominator - torch.logsumexp(positive_scores, dim=0)
            loss = loss + math.log(len(positive_indices))  # scalar, (3)
        per_anchor.append(loss)
        valid_losses.append(loss)

    if reduction == "none":
        return torch.stack(per_anchor)                   # [M], пропущенные anchors — нули
    if not valid_losses:
        return features.reshape(-1)[0] * 0.0             # дифференцируемый ноль
    losses = torch.stack(valid_losses)                   # [K]
    return losses.mean() if reduction == "mean" else losses.sum()


def cross_entropy_reference(logits: Tensor, targets: Tensor, reduction: str = "mean") -> Tensor:
    """CE = logsumexp(logits) - logit истинного класса; независимый цикл."""
    if logits.ndim != 2 or any(size < 1 for size in logits.shape):
        raise ValueError("logits must have nonempty shape [B, C]")
    if targets.shape != (logits.shape[0],) or targets.dtype != torch.long:
        raise ValueError("targets must be int64 [B]")
    if not torch.isfinite(logits).all() or ((targets < 0) | (targets >= logits.shape[1])).any():
        raise ValueError("invalid logits or targets")
    if reduction not in ("none", "mean", "sum"):
        raise ValueError("unknown reduction")
    losses = []
    for sample in range(logits.shape[0]):
        row = logits[sample]                             # [C]
        centered = row - row.max().detach()              # [C], сдвиг сохраняет вероятности
        losses.append(torch.logsumexp(centered, dim=0) - centered[targets[sample]])
    values = torch.stack(losses)                         # [B]
    if reduction == "none":
        return values
    return values.mean() if reduction == "mean" else values.sum()
