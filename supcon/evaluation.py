"""Accuracy, macro F1 и confusion matrix по всем классам, без градиентов."""

import time

from sklearn.metrics import confusion_matrix, f1_score
import torch

from .losses import CrossEntropyLoss
from .training import synchronize


@torch.no_grad()
def evaluate_classifier(model, loader, device, num_classes: int, *, include_predictions: bool = False):
    """Вызывающий код решает, validation это или однократный финальный test.

    Суммируем CE по примерам, чтобы неполный последний батч имел верный вес.
    Матрица: строки — истинный класс, столбцы — предсказанный.
    """
    model.eval()
    targets, predictions = [], []
    total_loss = 0.0
    criterion = CrossEntropyLoss(reduction="sum")
    synchronize(device)
    start = time.perf_counter()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)                           # [B,C]
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite evaluation loss")
        total_loss += float(loss.item())
        targets.extend(labels.cpu().tolist())
        predictions.extend(logits.argmax(1).cpu().tolist())
    if not targets:
        raise ValueError("Evaluation loader is empty")
    synchronize(device)
    classes = list(range(num_classes))
    result = {"loss": total_loss / len(targets),
              "accuracy": sum(a == b for a, b in zip(targets, predictions)) / len(targets),
              "macro_f1": float(f1_score(targets, predictions, labels=classes, average="macro", zero_division=0)),
              "confusion_matrix": confusion_matrix(targets, predictions, labels=classes).tolist(),
              "n_samples": len(targets), "seconds": time.perf_counter() - start}
    if include_predictions:
        result.update(targets=targets, predictions=predictions)
    return result
