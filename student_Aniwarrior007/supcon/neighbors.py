"""Оценка encoder через ближайших соседей, без обучения classifier."""

import torch
from torch import nn
from sklearn.metrics import confusion_matrix, f1_score

from .losses import l2_normalize


@torch.no_grad()
def collect_features(encoder: nn.Module, loader, device="cpu"):
    """Собрать признаки [N,D] и метки [N]; сохранить режимы всех слоёв.

    Loader должен использовать eval-преобразования, в том числе для train-bank.
    Метод не меняет параметры, gradients или статистики BatchNorm.
    """
    modes = [(module, module.training) for module in encoder.modules()]
    features, targets = [], []
    encoder.eval()
    try:
        for images, labels in loader:
            vectors = encoder(images.to(device))
            if vectors.ndim != 2 or vectors.shape[0] != len(labels):
                raise ValueError("Encoder must return [batch_size, feature_dim]")
            features.append(vectors.detach().cpu())
            targets.append(torch.as_tensor(labels).detach().cpu())
    finally:
        # Прямое восстановление флагов сохраняет и смешанный train/eval режим.
        for module, mode in modes:
            module.training = mode
    if not features:
        raise ValueError("Feature loader is empty")
    vectors, labels = torch.cat(features), torch.cat(targets)
    _validate_features(vectors, "features")
    _validate_labels(labels, len(vectors))
    return vectors, labels


def _validate_features(features, name):
    if not isinstance(features, torch.Tensor) or features.ndim != 2 or not all(features.shape):
        raise ValueError(f"{name} must have nonempty shape [N,D]")
    if not features.is_floating_point() or not torch.isfinite(features).all():
        raise ValueError(f"{name} must contain finite floating-point values")


def _validate_labels(labels, size):
    if (not isinstance(labels, torch.Tensor) or labels.ndim != 1 or len(labels) != size
            or labels.dtype not in (torch.int32, torch.int64) or (labels < 0).any()):
        raise ValueError("Labels must be nonnegative integer tensor [N]")


def _positive_integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


@torch.no_grad()
def nearest_neighbors(queries, bank, k, *, query_chunk_size=128, bank_chunk_size=4096,
                      exclude_bank_indices=None):
    """Cosine-поиск: queries [Q,D], bank [N,D] -> scores и indices [Q,k].

    При равных scores первым идёт меньший индекс bank. Чтобы искать соседей
    внутри самого bank, явно передайте exclude_bank_indices=torch.arange(N).
    -1 означает, что для соответствующего запроса исключение не требуется.
    Матрица [Q,N] целиком не создаётся; расчёт идёт на CPU.
    """
    _validate_features(queries, "queries")
    _validate_features(bank, "bank")
    if queries.shape[1] != bank.shape[1]:
        raise ValueError("Queries and bank must have the same feature dimension")
    for value, name in [(k, "k"), (query_chunk_size, "query_chunk_size"),
                        (bank_chunk_size, "bank_chunk_size")]:
        _positive_integer(value, name)
    excluded = torch.full((len(queries),), -1, dtype=torch.long)
    if exclude_bank_indices is not None:
        _validate_labels_with_exclusion(exclude_bank_indices, len(queries), len(bank))
        excluded = exclude_bank_indices.detach().cpu().long()
    available = len(bank) - int((excluded >= 0).any())
    if k > available:
        raise ValueError("k exceeds the number of eligible bank examples")
    dtype = torch.float64 if queries.dtype == torch.float64 or bank.dtype == torch.float64 else torch.float32
    queries = l2_normalize(queries.detach().cpu().to(dtype))
    bank = l2_normalize(bank.detach().cpu().to(dtype))
    all_scores, all_indices = [], []
    for start in range(0, len(queries), query_chunk_size):
        query = queries[start:start + query_chunk_size]
        best_scores = torch.empty((len(query), 0), dtype=dtype)
        best_indices = torch.empty((len(query), 0), dtype=torch.long)
        for bank_start in range(0, len(bank), bank_chunk_size):
            block = bank[bank_start:bank_start + bank_chunk_size]
            scores = query @ block.T                    # [q_chunk, bank_chunk]
            indices = torch.arange(bank_start, bank_start + len(block)).expand(len(query), -1)
            scores.masked_fill_(indices == excluded[start:start + len(query), None], -torch.inf)
            candidates = torch.cat((best_scores, scores), dim=1)
            candidate_indices = torch.cat((best_indices, indices), dim=1)
            order = candidates.argsort(dim=1, descending=True, stable=True)[:, :k]
            best_scores = candidates.gather(1, order)
            best_indices = candidate_indices.gather(1, order)
        all_scores.append(best_scores)
        all_indices.append(best_indices)
    return torch.cat(all_scores), torch.cat(all_indices)


def _validate_labels_with_exclusion(indices, queries, bank_size):
    if (not isinstance(indices, torch.Tensor) or indices.ndim != 1 or len(indices) != queries
            or indices.dtype not in (torch.int32, torch.int64)
            or (indices < -1).any() or (indices >= bank_size).any()):
        raise ValueError("exclude_bank_indices must have shape [Q] and values -1..N-1")


def predict_knn(queries, bank, bank_labels, k, **search_options):
    """Равные голоса соседей; ничья классов разрешается меньшей меткой."""
    _validate_labels(bank_labels, len(bank))
    _, indices = nearest_neighbors(queries, bank, k, **search_options)
    return _vote(bank_labels, indices)


def _vote(bank_labels, indices):
    labels = bank_labels.detach().cpu().long()[indices]   # [Q,k]
    votes = torch.zeros((len(indices), int(bank_labels.max()) + 1), dtype=torch.long)
    votes.scatter_add_(1, labels, torch.ones_like(labels))
    return votes.argmax(dim=1)


def classification_metrics(targets, predictions, num_classes):
    _positive_integer(num_classes, "num_classes")
    _validate_labels(targets, len(predictions))
    _validate_labels(predictions, len(targets))
    if not len(targets) or max(int(targets.max()), int(predictions.max())) >= num_classes:
        raise ValueError("Targets/predictions must be nonempty and smaller than num_classes")
    targets, predictions = targets.cpu(), predictions.cpu()
    classes = list(range(num_classes))
    return {"accuracy": int((targets == predictions).sum()) / len(targets),
            "macro_f1": float(f1_score(targets, predictions, labels=classes,
                                       average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(targets, predictions, labels=classes).tolist(),
            "n_samples": len(targets)}


def select_k_on_validation(bank, bank_labels, validation, validation_labels, candidates,
                           num_classes, **search_options):
    """Выбрать k только по validation accuracy; при равенстве выбрать меньшее k."""
    candidates = sorted(set(candidates))
    if not candidates:
        raise ValueError("At least one candidate k is required")
    for k in candidates:
        _positive_integer(k, "k")
    _validate_labels(bank_labels, len(bank))
    # Один поиск до max(k), затем разные голосования по тем же соседям.
    _, indices = nearest_neighbors(validation, bank, max(candidates), **search_options)
    results = []
    for k in candidates:
        predictions = _vote(bank_labels, indices[:, :k])
        metrics = classification_metrics(validation_labels, predictions, num_classes)
        results.append({"k": k, **metrics})
    selected = max(results, key=lambda row: (row["accuracy"], -row["k"]))["k"]
    return selected, results
