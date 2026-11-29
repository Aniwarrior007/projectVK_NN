"""Векторизованные формулы (1)–(3) SupCon и стандартный CE baseline.

Вход контрастивных функций: [B, V, D]. По умолчанию нормируем проекции
внутри loss и возвращаем среднее по допустимым anchors, без tau/base_tau.
Для сопоставления с формулами см. losses_reference.py и docs/losses.md.
"""

import math
from numbers import Real

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _validate_vectors(vectors: Tensor) -> Tensor:
    if not isinstance(vectors, Tensor):
        raise TypeError("vectors must be a torch.Tensor")
    if vectors.ndim < 1 or vectors.numel() == 0:
        raise ValueError("vectors must have nonempty dimensions")
    if vectors.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise TypeError("vectors must have a real floating-point dtype")
    if not torch.isfinite(vectors).all():
        raise ValueError("vectors must contain only finite values")
    # [*, D] -> [*, D]: низкую точность повышаем до float32, float64 сохраняем.
    return vectors.float() if vectors.dtype in (torch.float16, torch.bfloat16) else vectors


def l2_normalize(vectors: Tensor, eps: float = 1e-12) -> Tensor:
    """v / max(||v||_2, eps) вдоль последней оси [*, D].

    Нулевой вектор остаётся нулевым; для нормы < eps длина результата < 1.
    Масштабирование до расчёта нормы предотвращает overflow больших входов.
    """
    vectors = _validate_vectors(vectors)
    if not isinstance(eps, Real) or isinstance(eps, bool) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    if eps < torch.finfo(vectors.dtype).tiny or eps > torch.finfo(vectors.dtype).max:
        raise ValueError("eps is not representable as a normal number in the working dtype")
    # [*, 1]: общий для строки масштаб сокращается в дроби. detach не меняет
    # производную нормализации, но исключает лишнюю ветку через выбор максимума.
    scale = vectors.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
    scaled = vectors / scale                            # [*, D]
    norms = torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)  # [*, 1]
    denominator = torch.maximum(norms, eps / scale)      # [*, 1]
    return scaled / denominator                         # [*, D]


def cosine_similarity(left: Tensor, right: Tensor, eps: float = 1e-12) -> Tensor:
    """Скалярное произведение L2-нормированных векторов: [*, D] -> [*].

    Входы должны иметь одинаковую форму и устройство. Для нулевого вектора
    используем конечное соглашение normalize с eps; геометрический cosine
    для нулевого вектора математически не определён.
    """
    if left.shape != right.shape or left.device != right.device:
        raise ValueError("left and right must have the same shape and device")
    return (l2_normalize(left, eps) * l2_normalize(right, eps)).sum(dim=-1)


def pairwise_cosine_similarity(vectors: Tensor, eps: float = 1e-12) -> Tensor:
    """Все попарные cosine similarity: [M, D] -> [M, M]."""
    if vectors.ndim != 2:
        raise ValueError("vectors must have shape [n_vectors, embedding_dim]")
    normalized = l2_normalize(vectors, eps)               # [M, D]
    # autocast не должен возвращать fp16-матрицу после явного повышения точности.
    with torch.autocast(device_type=vectors.device.type, enabled=False):
        return normalized @ normalized.T                # [M, M]


def _validate_labels(labels: Tensor, batch_size: int) -> None:
    if not isinstance(labels, Tensor):
        raise TypeError("labels must be a torch.Tensor or None")
    if labels.ndim != 1 or labels.shape[0] != batch_size:
        raise ValueError("labels must have shape [batch_size]")
    if labels.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError("labels must have an integer dtype")


def build_contrastive_masks(
    batch_size: int, n_views: int, labels: Tensor | None = None, *,
    device: torch.device | str | None = None,
) -> tuple[Tensor, Tensor]:
    """Позитивная и негативная булевы маски [M, M], M=B*V.

    Порядок sample-major: все views объекта 0, затем объекта 1 и т.д.
    Без меток позитивы — другие views того же исходного изображения.
    Диагональ False в ОБЕИХ масках; их объединение — все допустимые сравнения.
    """
    for name, value in (("batch_size", batch_size), ("n_views", n_views)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if labels is not None:
        _validate_labels(labels, batch_size)
    if device is None:
        device = labels.device if labels is not None else torch.device("cpu")
    identities = torch.arange(batch_size, device=device) if labels is None else labels.to(device)
    expanded = identities.repeat_interleave(n_views)     # [M], не repeat(V)!
    same_identity = expanded[:, None] == expanded[None, :]  # [M, M]
    not_self = ~torch.eye(batch_size * n_views, dtype=torch.bool, device=device)
    positives = same_identity & not_self                # [M, M]
    negatives = ~same_identity & not_self                # [M, M]
    return positives, negatives


def _validate_options(temperature: float, formulation: str, reduction: str, no_positive: str) -> None:
    if (not isinstance(temperature, Real) or isinstance(temperature, bool)
            or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError("temperature must be finite and positive")
    if formulation not in ("out", "in"):
        raise ValueError("formulation must be 'out' or 'in'")
    if reduction not in ("mean", "sum", "none"):
        raise ValueError("reduction must be 'mean', 'sum' or 'none'")
    if no_positive not in ("error", "skip"):
        raise ValueError("no_positive must be 'error' or 'skip'")


def contrastive_loss(
    features: Tensor, labels: Tensor | None = None, *, temperature: float = 0.1,
    formulation: str = "out", reduction: str = "mean", no_positive: str = "error",
    normalize: bool = True,
) -> Tensor:
    """Формула (2) для out, (3) для in; без меток и V=2 также (1).

    features: [B, V, D]. normalize=False предполагает уже L2-нормированный
    вход. mean усредняет только anchors с позитивами; sum соответствует
    сумме статьи. none возвращает [B*V] в sample-major порядке.
    При no_positive='skip' отсутствующие anchors получают ноль в none;
    если допустимых anchors нет вообще, возвращается дифференцируемый ноль.
    Такие точки всё ещё могут быть негативами для других anchors.
    """
    _validate_options(temperature, formulation, reduction, no_positive)
    if not isinstance(normalize, bool):
        raise TypeError("normalize must be bool")
    if not isinstance(features, Tensor):
        raise TypeError("features must be a torch.Tensor")
    if features.ndim != 3 or any(size == 0 for size in features.shape):
        raise ValueError("features must have nonempty shape [batch_size, n_views, embedding_dim]")
    work = _validate_vectors(features)                   # [B, V, D]
    batch_size, n_views, embedding_dim = work.shape
    count = batch_size * n_views
    positives, negatives = build_contrastive_masks(
        batch_size, n_views, labels, device=features.device,
    )                                                   # обе [M, M]
    counts = positives.sum(dim=1)                        # [M]
    valid = counts > 0                                  # [M]
    if no_positive == "error" and not valid.all():
        raise ValueError("Some anchors have no positive examples; use no_positive='skip' explicitly")
    if not valid.any():
        # Не вызываем logsumexp на пустых/all -inf строках. Ноль сохраняет
        # связь с autograd; берём один элемент, чтобы сумма огромных входов не overflow.
        zero = work.reshape(-1)[0] * 0.0
        return zero.expand(count) if reduction == "none" else zero

    with torch.autocast(device_type=features.device.type, enabled=False):
        vectors = work.reshape(count, embedding_dim)     # [M, D]
        vectors = l2_normalize(vectors) if normalize else vectors
        similarities = vectors @ vectors.T              # [M, M]
        candidates = positives | negatives               # [M, M], диагональ False
        # Вычитаем максимум по допустимым кандидатам до деления на tau.
        # Вероятности от сдвига строки не меняются; масштаб logits становится удобнее.
        row_max = similarities.masked_fill(~candidates, -torch.inf).amax(1, keepdim=True)
        centered = (similarities - row_max.detach()).masked_fill(~candidates, 0.0)
        logits = centered / temperature                  # [M, M]
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Logits overflow: increase temperature or use float64/normalized features")

        # Невалидные anchors исключаем ДО положительного logsumexp: иначе
        # logsumexp([-inf, ...]) создаёт неопределённый backward даже под where.
        active_logits = logits[valid]                    # [K, M]
        active_positives = positives[valid]               # [K, M]
        log_denominator = torch.logsumexp(
            active_logits.masked_fill(~candidates[valid], -torch.inf), dim=1,
        )                                                # [K]
        positive_counts = counts[valid].to(work.dtype)    # [K]
        if formulation == "out":
            log_probabilities = active_logits - log_denominator[:, None]  # [K, M]
            # where, а не умножение на маску: избегаем 0 * (-inf).
            positive_log_probabilities = torch.where(active_positives, log_probabilities, 0.0)
            losses = -positive_log_probabilities.sum(1) / positive_counts  # [K], (2)
        else:
            log_numerator = torch.logsumexp(
                active_logits.masked_fill(~active_positives, -torch.inf), dim=1,
            )                                            # [K]
            losses = log_denominator - log_numerator + positive_counts.log()  # [K], (3)

        if reduction == "mean":
            return losses.mean()                         # scalar, K допустимых anchors
        if reduction == "sum":
            return losses.sum()                          # scalar, сумма статьи
        result = torch.zeros(count, dtype=losses.dtype, device=features.device)
        return result.index_copy(0, valid.nonzero(as_tuple=True)[0], losses)  # [M]


class SupConLoss(nn.Module):
    """Основной SupCon, формула (2), усреднение ВНЕ log.

    labels=None включает маску SimCLR; V=2 даёт точно формулу (1).
    Для V>2 это обобщение: все остальные views изображения — позитивы.
    """

    def __init__(
        self, temperature: float = 0.1, *, reduction: str = "mean",
        no_positive: str = "error", normalize: bool = True,
    ) -> None:
        super().__init__()
        _validate_options(temperature, "out", reduction, no_positive)
        self.temperature = temperature
        self.reduction = reduction
        self.no_positive = no_positive
        self.normalize = normalize

    def forward(self, features: Tensor, labels: Tensor | None = None) -> Tensor:
        return contrastive_loss(
            features, labels, temperature=self.temperature, formulation="out",
            reduction=self.reduction, no_positive=self.no_positive, normalize=self.normalize,
        )


class SupConInLoss(SupConLoss):
    """Альтернативный SupCon, формула (3), усреднение ВНУТРИ log."""

    def forward(self, features: Tensor, labels: Tensor | None = None) -> Tensor:
        return contrastive_loss(
            features, labels, temperature=self.temperature, formulation="in",
            reduction=self.reduction, no_positive=self.no_positive, normalize=self.normalize,
        )


class SimCLRLoss(SupConLoss):
    """Формула (1) при V=2; для V>2 — out-обобщение по views одного объекта."""

    def forward(self, features: Tensor) -> Tensor:
        return super().forward(features, labels=None)


class CrossEntropyLoss(nn.Module):
    """Стандартный baseline по классам, без номера (1)–(3) в статье.

    logits: [B, C] — НЕ вероятности и не нормированные проекции.
    targets: [B] — индексы классов. PyTorch вычисляет устойчивый log-softmax.
    """

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError("reduction must be 'mean', 'sum' or 'none'")
        self.reduction = reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        if logits.ndim != 2 or any(size == 0 for size in logits.shape):
            raise ValueError("logits must have nonempty shape [batch_size, num_classes]")
        _validate_labels(targets, logits.shape[0])
        if targets.device != logits.device:
            raise ValueError("targets and logits must be on the same device")
        if ((targets < 0) | (targets >= logits.shape[1])).any():
            raise ValueError("targets must be valid class indices")
        work = _validate_vectors(logits)
        return F.cross_entropy(work, targets.long(), reduction=self.reduction)
