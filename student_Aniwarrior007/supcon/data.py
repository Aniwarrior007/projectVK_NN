"""CIFAR-10/100, независимые views, стратифицированное разбиение и DataLoader.

Контрастивный train возвращает [B,2,3,32,32], classification/eval — [B,3,32,32].
Скачивание всегда задаётся явно download=True. См. docs/architecture.md.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from numbers import Real
from pathlib import Path
import random

import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


# Фиксированные статистики из CIFAR-пайплайна HobbitLong/SupContrast:
# commit 66a8fe53880d6a1084b2e4e0db0a019024d6d41a, main_supcon.py.
# Они не оцениваются на validation/test. ImageNet mean/std здесь не подходят.
CIFAR_STATS = {
    "cifar10": {"num_classes": 10, "mean": (0.4914, 0.4822, 0.4465),
                "std": (0.2023, 0.1994, 0.2010)},
    "cifar100": {"num_classes": 100, "mean": (0.5071, 0.4867, 0.4408),
                 "std": (0.2675, 0.2565, 0.2761)},
}


def _validate_seed(seed: int) -> None:
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")


def seed_everything(seed: int) -> None:
    """Начальные RNG Python/NumPy/PyTorch; не обещает детерминизм всех GPU kernels.

    Вызывать перед созданием модели/итерацией loader. При num_workers=0
    аугментации используют RNG основного процесса, поэтому один seed loader
    не заменяет этот вызов.
    """
    _validate_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_worker(worker_id: int) -> None:
    """PyTorch уже задаёт torch seed worker; согласуем NumPy и Python random."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class TwoViewTransform:
    """Два независимых случайных преобразования одного исходного изображения.

    Один вызов возвращает [2,3,32,32]. RNG между views НЕ сбрасывается:
    одинаковые views допустимы случайно, но не получаются копированием тензора.
    """

    def __init__(self, transform: Callable) -> None:
        self.transform = transform

    def __call__(self, image) -> Tensor:
        first = self.transform(image)                   # [3,32,32], первый случайный view
        second = self.transform(image)                  # [3,32,32], новый случайный view
        return torch.stack((first, second), dim=0)        # [2,3,32,32]


def build_transforms(stage: str = "contrastive", dataset: str = "cifar10") -> Callable:
    """contrastive — два сильных views; classification — один; eval — без случайности.

    Вход — PIL RGB-изображение из CIFAR; ToTensor переводит [0,255] в [0,1].
    Normalize затем стандартизует каждый канал, а не L2-нормирует изображение.
    """
    if dataset not in CIFAR_STATS:
        raise ValueError("dataset must be 'cifar10' or 'cifar100'")
    statistics = CIFAR_STATS[dataset]
    finish = [transforms.ToTensor(), transforms.Normalize(statistics["mean"], statistics["std"])]
    if stage == "contrastive":
        transform = transforms.Compose([
            transforms.RandomResizedCrop(32, scale=(0.2, 1.0), antialias=True),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            *finish,
        ])
        return TwoViewTransform(transform)
    if stage == "classification":
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(p=0.5), *finish,
        ])
    if stage == "eval":
        return transforms.Compose(finish)
    raise ValueError("stage must be 'contrastive', 'classification' or 'eval'")


def stratified_split(
    labels: Sequence[int], validation_fraction: float = 0.1, seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Индексы train/validation, стратифицированные по классам ДО аугментаций.

    Используем локальный random_state: функция не меняет глобальные RNG.
    Ошибка sklearn при слишком малой выборке полезнее скрытого нестратифицированного split.
    """
    _validate_seed(seed)
    if (not isinstance(validation_fraction, Real) or isinstance(validation_fraction, bool)
            or not math.isfinite(validation_fraction) or not 0 < validation_fraction < 1):
        raise ValueError("validation_fraction must be between 0 and 1")
    targets = np.asarray(labels)
    if targets.ndim != 1 or targets.size < 2 or not np.issubdtype(targets.dtype, np.integer):
        raise ValueError("labels must be a nonempty one-dimensional integer sequence")
    indices = np.arange(len(targets))                     # индексы исходных изображений
    train_indices, validation_indices = train_test_split(
        indices, test_size=float(validation_fraction), random_state=seed, stratify=targets,
    )
    return train_indices.tolist(), validation_indices.tolist()


class TransformedSubset(Dataset):
    """Одна исходная выборка, отдельные индексы и преобразования для каждой части.

    Обёртка не меняет dataset.transform и не копирует массив изображений CIFAR.
    Не наследуем Subset: его пакетный __getitems__ мог бы обойти наше преобразование.
    """

    def __init__(self, dataset: Dataset, indices: Sequence[int], transform: Callable) -> None:
        self.dataset = dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        image, target = self.dataset[self.indices[index]]
        return self.transform(image), target


@dataclass
class CIFARLoaders:
    """Три загрузчика и метаданные split для сохранения будущего эксперимента."""

    train: DataLoader
    validation: DataLoader
    test: DataLoader
    num_classes: int
    train_indices: list[int]
    validation_indices: list[int]


def build_loaders(
    dataset: str = "cifar10", data_dir: str | Path = "data", batch_size: int = 128,
    seed: int = 42, num_workers: int = 0, *, stage: str = "contrastive",
    validation_fraction: float = 0.1, download: bool = False,
    pin_memory: bool = False, drop_last: bool = False,
) -> CIFARLoaders:
    """Построить CIFAR train/validation/test без использования test в split.

    stage управляет только train; validation/test всегда с eval-преобразованиями.
    seed фиксирует split, shuffle и начальные RNG workers. При num_workers=0
    для повторения самих аугментаций дополнительно вызывайте seed_everything.
    batch_size — число ИСХОДНЫХ изображений, а не views; eval не отбрасывает хвост.
    """
    _validate_seed(seed)
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(num_workers, int) or isinstance(num_workers, bool) or num_workers < 0:
        raise ValueError("num_workers must be a nonnegative integer")
    if stage not in ("contrastive", "classification"):
        raise ValueError("loader stage must be 'contrastive' or 'classification'")
    train_transform = build_transforms(stage, dataset)     # валидирует также имя датасета
    eval_transform = build_transforms("eval", dataset)
    dataset_class = datasets.CIFAR10 if dataset == "cifar10" else datasets.CIFAR100
    # Общая train-основа без преобразований: split выполняется по исходным меткам.
    base_train = dataset_class(root=str(data_dir), train=True, transform=None, download=download)
    train_indices, validation_indices = stratified_split(base_train.targets, validation_fraction, seed)
    train_set = TransformedSubset(base_train, train_indices, train_transform)
    validation_set = TransformedSubset(base_train, validation_indices, eval_transform)
    test_set = dataset_class(root=str(data_dir), train=False, transform=eval_transform, download=download)
    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory,
                  worker_init_fn=seed_worker)
    # Отдельные генераторы не позволяют итерации validation изменить shuffle train.
    train_loader = DataLoader(train_set, shuffle=True, drop_last=drop_last,
                              generator=torch.Generator().manual_seed(seed), **common)
    validation_loader = DataLoader(validation_set, shuffle=False, drop_last=False,
                                   generator=torch.Generator().manual_seed(seed + 1), **common)
    test_loader = DataLoader(test_set, shuffle=False, drop_last=False,
                             generator=torch.Generator().manual_seed(seed + 2), **common)
    return CIFARLoaders(train_loader, validation_loader, test_loader,
                        CIFAR_STATS[dataset]["num_classes"], train_indices, validation_indices)
