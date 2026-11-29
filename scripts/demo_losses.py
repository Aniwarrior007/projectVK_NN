"""Небольшая демонстрация: python -m scripts.demo_losses (без скачивания данных)."""

import torch

from supcon.losses import (
    CrossEntropyLoss, SimCLRLoss, SupConInLoss, SupConLoss,
    build_contrastive_masks, l2_normalize, pairwise_cosine_similarity,
)
from supcon.losses_reference import contrastive_loss_reference, cross_entropy_reference


def main() -> None:
    torch.set_printoptions(precision=4, sci_mode=False)
    # B=3 изображения, V=2 views, D=3 координаты; пример полностью искусственный.
    features = torch.tensor([
        [[1.0, 0.2, 0.0], [0.9, 0.3, 0.1]],
        [[0.8, 0.5, 0.0], [0.7, 0.4, 0.2]],
        [[0.0, 0.2, 1.0], [0.1, 0.0, 0.9]],
    ], dtype=torch.float64, requires_grad=True)           # [3, 2, 3]
    labels = torch.tensor([0, 0, 1])                     # [3]
    vectors = l2_normalize(features).reshape(6, 3)        # [6, 3], sample-major
    similarities = pairwise_cosine_similarity(vectors)   # [6, 6]
    positives, negatives = build_contrastive_masks(3, 2, labels)
    print("Искусственный пример, не эксперимент CIFAR.")
    print("Исходные features [B,V,D]:", tuple(features.shape))
    print("Нормированные векторы [M,D]:\n", vectors.detach())
    print("Матрица cosine similarity [M,M]:\n", similarities.detach())
    print("Positive mask [M,M]:\n", positives.int())
    print("Negative mask [M,M]:\n", negatives.int())
    print("Для anchor=0 позитивы:", positives[0].nonzero().flatten().tolist())
    print("Для anchor=0 негативы:", negatives[0].nonzero().flatten().tolist())

    for name, loss_fn, reference_labels, formulation in [
        ("SimCLR, (1)", SimCLRLoss(), None, "out"),
        ("SupCon out, (2)", SupConLoss(), labels, "out"),
        ("SupCon in, (3)", SupConInLoss(), labels, "in"),
    ]:
        reference = contrastive_loss_reference(features, reference_labels, formulation=formulation)
        vectorized = loss_fn(features) if reference_labels is None else loss_fn(features, labels)
        torch.testing.assert_close(reference, vectorized)
        print(f"{name}: циклы={reference.item():.8f}, векторизация={vectorized.item():.8f}")

    logits = torch.tensor([[2.0, 0.0], [0.2, 1.3]], dtype=torch.float64)  # [B=2,C=2]
    targets = torch.tensor([0, 1])                       # [B=2]
    ce = CrossEntropyLoss()(logits, targets)
    torch.testing.assert_close(ce, cross_entropy_reference(logits, targets))
    print(f"Cross-entropy baseline: {ce.item():.8f}")
    SupConLoss()(features, labels).backward()
    print("Градиенты features [B,V,D] конечны:", bool(torch.isfinite(features.grad).all()))


if __name__ == "__main__":
    main()
