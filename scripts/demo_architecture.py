"""Один батч через компоненты: python -m scripts.demo_architecture.

По умолчанию используется FakeData, без сети. --real-data включает CIFAR,
а --download дополнительно разрешает его скачивание. Обучения здесь нет.
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import FakeData
from torchvision.utils import save_image

from supcon.data import CIFAR_STATS, build_loaders, build_transforms, seed_everything
from supcon.losses import SupConLoss
from supcon.models import LinearClassifier, SupConModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Проследить формы тензоров на одном батче")
    parser.add_argument("--backbone", choices=["resnet18", "resnet50"], default="resnet18")
    parser.add_argument("--dataset", choices=["cifar10", "cifar100"], default="cifar10")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--real-data", action="store_true", help="Использовать настоящий CIFAR")
    parser.add_argument("--download", action="store_true", help="Разрешить скачивание CIFAR")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--save-views", default="outputs/architecture/views.png")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.download and not args.real_data:
        parser.error("--download requires --real-data")
    seed_everything(42)
    torch.set_num_threads(1)
    if args.real_data:
        loader = build_loaders(args.dataset, args.data_dir, args.batch_size, download=args.download).train
        print("Настоящий CIFAR: демонстрация одного батча, без обучения.")
    else:
        dataset = FakeData(size=args.batch_size, image_size=(3, 32, 32),
                           num_classes=CIFAR_STATS[args.dataset]["num_classes"],
                           transform=build_transforms("contrastive", args.dataset))
        loader = DataLoader(dataset, batch_size=args.batch_size)
        print("Искусственные RGB-изображения FakeData, не эксперимент CIFAR.")
    views, labels = next(iter(loader))                   # [B,2,3,32,32], [B]
    batch_size, n_views = views.shape[:2]
    print("Два независимых views:", tuple(views.shape))
    print("Метки:", tuple(labels.shape))
    images = views.reshape(batch_size * n_views, 3, 32, 32)  # sample-major
    print("Объединённые views:", tuple(images.shape))
    model = SupConModel(args.backbone).eval()

    # Hooks только наблюдают выходы настоящего forward; не дублируем ResNet.
    shapes = {}
    handles = []
    for name in ("conv1", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool", "fc"):
        module = getattr(model.encoder.network, name)
        handles.append(module.register_forward_hook(
            lambda module, inputs, output, name=name: shapes.__setitem__(name, tuple(output.shape))))
    try:
        with torch.no_grad():
            features = model.encoder(images)            # [2B,D], L2
            projections = model.head(features)          # [2B,128], L2
    finally:
        for handle in handles:
            handle.remove()
    for name, shape in shapes.items():
        print(f"  Encoder {name}: {shape}")
    print("Нормированные признаки encoder:", tuple(features.shape))
    print("Projection MLP hidden:", (batch_size * n_views, model.head.layers[0].out_features))
    print("Нормированные проекции:", tuple(projections.shape))
    embeddings = projections.reshape(batch_size, n_views, -1)  # [B,2,128]
    print("Вход SupConLoss:", tuple(embeddings.shape))
    print("Loss конечен:", bool(torch.isfinite(SupConLoss(normalize=False)(embeddings, labels))))
    print("Диапазон норм encoder:", features.norm(dim=1).amin().item(), features.norm(dim=1).amax().item())
    print("Диапазон норм head:", projections.norm(dim=1).amin().item(), projections.norm(dim=1).amax().item())

    classifier = LinearClassifier(model.encoder.feature_dim, CIFAR_STATS[args.dataset]["num_classes"])
    with torch.no_grad():
        # Для показа размерностей берём первый view. В линейном обучении
        # используются отдельные single-view classification-преобразования.
        logits = classifier(features[::n_views])         # [B,D] -> [B,C], head не вызывается
    print("Classifier на признаках encoder (первый view):", tuple(logits.shape))
    model.encoder.freeze()
    model.train()
    print("После freeze() и model.train(): encoder.training =", model.encoder.training)

    statistics = CIFAR_STATS[args.dataset]
    mean = views.new_tensor(statistics["mean"]).reshape(1, 1, 3, 1, 1)
    std = views.new_tensor(statistics["std"]).reshape(1, 1, 3, 1, 1)
    pixels = (views * std + mean).clamp(0, 1)             # отменяем channel Normalize для картинки
    destination = Path(args.save_views)
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_image(pixels.reshape(-1, 3, 32, 32), destination, nrow=2, padding=4)
    print("Пары views по строкам сохранены:", destination)


if __name__ == "__main__":
    main()
