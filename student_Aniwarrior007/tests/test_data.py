"""CIFAR API проверяется локальными мини-выборками; сеть не используется."""

import random

import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import Dataset, RandomSampler, SequentialSampler
from torchvision import transforms

from supcon import data


class TinyCIFAR10(Dataset):
    """Совместимый с CIFAR конструктор и targets, но изображения искусственные."""

    num_classes = 10

    def __init__(self, root, train=True, transform=None, download=False):
        self.train = train
        self.transform = transform
        self.download = download
        self.targets = np.repeat(np.arange(self.num_classes), 12 if train else 2).tolist()

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        pixels = np.random.default_rng(index).integers(0, 256, (32, 32, 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
        if self.transform is not None:
            image = self.transform(image)
        return image, self.targets[index]


class TinyCIFAR100(TinyCIFAR10):
    num_classes = 100


@pytest.fixture
def fake_cifar(monkeypatch):
    monkeypatch.setattr(data.datasets, "CIFAR10", TinyCIFAR10)
    monkeypatch.setattr(data.datasets, "CIFAR100", TinyCIFAR100)


def test_two_views_call_transform_twice_instead_of_copying():
    calls = []

    def transform(image):
        calls.append(image)
        return torch.full((3, 32, 32), float(len(calls)))

    image = object()
    views = data.TwoViewTransform(transform)(image)
    assert calls == [image, image]
    assert views.shape == (2, 3, 32, 32)
    assert torch.all(views[0] == 1) and torch.all(views[1] == 2)


@pytest.mark.parametrize("dataset", ["cifar10", "cifar100"])
def test_contrastive_transforms_have_required_operations(dataset):
    augmentation = data.build_transforms("contrastive", dataset)
    operations = augmentation.transform.transforms
    assert isinstance(operations[0], transforms.RandomResizedCrop)
    assert operations[0].size == (32, 32) and operations[0].scale == (0.2, 1.0)
    assert isinstance(operations[1], transforms.RandomHorizontalFlip)
    assert isinstance(operations[2], transforms.RandomApply) and operations[2].p == 0.8
    assert isinstance(operations[2].transforms[0], transforms.ColorJitter)
    assert isinstance(operations[3], transforms.RandomGrayscale) and operations[3].p == 0.2
    image = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
    result = augmentation(image)
    assert result.shape == (2, 3, 32, 32) and result.dtype == torch.float32
    assert torch.isfinite(result).all()


@pytest.mark.parametrize("dataset", ["cifar10", "cifar100"])
def test_eval_transform_is_deterministic_and_normalizes_channels(dataset):
    transform = data.build_transforms("eval", dataset)
    image = Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8))
    first = transform(image)
    second = transform(image)
    assert first.shape == (3, 32, 32)
    assert torch.equal(first, second)
    mean = torch.tensor(data.CIFAR_STATS[dataset]["mean"])
    std = torch.tensor(data.CIFAR_STATS[dataset]["std"])
    torch.testing.assert_close(first[:, 0, 0], (128 / 255.0 - mean) / std)
    assert len(transform.transforms) == 2


def test_classification_transform_returns_one_view():
    image = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
    assert data.build_transforms("classification")(image).shape == (3, 32, 32)


def test_stratified_split_is_reproducible_disjoint_and_complete():
    labels = np.repeat(np.arange(10), 100)
    train_indices, validation_indices = data.stratified_split(labels, seed=42)
    assert (train_indices, validation_indices) == data.stratified_split(labels, seed=42)
    assert (train_indices, validation_indices) != data.stratified_split(labels, seed=43)
    assert len(train_indices) == 900 and len(validation_indices) == 100
    assert not set(train_indices) & set(validation_indices)
    assert set(train_indices) | set(validation_indices) == set(range(1000))
    assert np.bincount(labels[validation_indices]).tolist() == [10] * 10


def test_split_preserves_global_rng_state():
    data.seed_everything(13)
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    torch_before = torch.get_rng_state().clone()
    data.stratified_split(np.repeat(np.arange(10), 10))
    assert random.getstate() == python_before
    assert np.array_equal(np.random.get_state()[1], numpy_before[1])
    assert torch.equal(torch.get_rng_state(), torch_before)


@pytest.mark.parametrize("dataset, num_classes", [("cifar10", 10), ("cifar100", 100)])
@pytest.mark.parametrize("stage", ["contrastive", "classification"])
def test_loaders_use_train_split_and_separate_transforms(fake_cifar, dataset, num_classes, stage, tmp_path):
    loaders = data.build_loaders(dataset, tmp_path, batch_size=7, seed=42,
                                 stage=stage, validation_fraction=1 / 3)
    assert loaders.num_classes == num_classes
    assert len(loaders.train.dataset) == num_classes * 8
    assert len(loaders.validation.dataset) == num_classes * 4
    assert len(loaders.test.dataset) == num_classes * 2
    assert loaders.train.dataset.dataset is loaders.validation.dataset.dataset
    assert loaders.train.dataset.dataset.transform is None
    assert loaders.train.dataset.transform is not loaders.validation.dataset.transform
    assert not set(loaders.train_indices) & set(loaders.validation_indices)
    assert isinstance(loaders.train.sampler, RandomSampler)
    assert isinstance(loaders.validation.sampler, SequentialSampler)
    assert isinstance(loaders.test.sampler, SequentialSampler)
    assert not loaders.test.dataset.train and not loaders.test.dataset.download
    images, labels = next(iter(loaders.train))
    expected_shape = (7, 2, 3, 32, 32) if stage == "contrastive" else (7, 3, 32, 32)
    assert images.shape == expected_shape and labels.shape == (7,)
    for loader in [loaders.validation, loaders.test]:
        eval_images, eval_labels = next(iter(loader))
        assert eval_images.shape == (7, 3, 32, 32)
        assert 0 <= eval_labels.min() and eval_labels.max() < num_classes
        assert torch.equal(next(iter(loader))[0], eval_images)


def test_seed_reproduces_shuffle_and_augmentations_with_zero_workers(fake_cifar, tmp_path):
    def first_batch(seed):
        data.seed_everything(seed)
        loaders = data.build_loaders(data_dir=tmp_path, batch_size=5, seed=seed)
        return next(iter(loaders.train))

    images_a, labels_a = first_batch(42)
    images_b, labels_b = first_batch(42)
    assert torch.equal(images_a, images_b) and torch.equal(labels_a, labels_b)
    images_c, labels_c = first_batch(43)
    assert not torch.equal(images_a, images_c)


def test_validation_iteration_does_not_change_train_rng(fake_cifar, tmp_path):
    first = data.build_loaders(data_dir=tmp_path, batch_size=5)
    second = data.build_loaders(data_dir=tmp_path, batch_size=5)
    next(iter(first.validation))
    next(iter(first.test))
    data.seed_everything(15)
    images_a, labels_a = next(iter(first.train))
    data.seed_everything(15)
    images_b, labels_b = next(iter(second.train))
    assert torch.equal(images_a, images_b) and torch.equal(labels_a, labels_b)


def test_drop_last_affects_only_train(fake_cifar, tmp_path):
    loaders = data.build_loaders(data_dir=tmp_path, batch_size=7, drop_last=True)
    assert loaders.train.drop_last
    assert not loaders.validation.drop_last and not loaders.test.drop_last
    assert sum(len(labels) for _, labels in loaders.test) == len(loaders.test.dataset)


def test_one_worker_is_reproducible(fake_cifar, tmp_path):
    # Классы fake-выборок и seed_worker определены на верхнем уровне, поэтому
    # совместимы со spawn на macOS/Windows. Все итераторы исчерпываются.
    first = data.build_loaders(data_dir=tmp_path, batch_size=20, num_workers=1)
    second = data.build_loaders(data_dir=tmp_path, batch_size=20, num_workers=1)
    batches_a = list(first.train)
    batches_b = list(second.train)
    assert len(batches_a) == len(batches_b)
    for (images_a, labels_a), (images_b, labels_b) in zip(batches_a, batches_b):
        assert torch.equal(images_a, images_b) and torch.equal(labels_a, labels_b)


@pytest.mark.parametrize("fraction", [0, 1, -0.2, float("nan"), True])
def test_invalid_validation_fraction(fraction):
    with pytest.raises(ValueError, match="validation_fraction"):
        data.stratified_split([0, 0, 1, 1], fraction)


@pytest.mark.parametrize("labels", [[0], [[0, 1], [1, 0]], [0.0, 1.0]])
def test_invalid_split_labels(labels):
    with pytest.raises(ValueError, match="labels"):
        data.stratified_split(labels)


@pytest.mark.parametrize("options", [dict(dataset="unknown"), dict(stage="eval"), dict(batch_size=0),
                                    dict(num_workers=-1), dict(seed=-1)])
def test_invalid_loader_configuration(options):
    with pytest.raises(ValueError):
        data.build_loaders(**options)


def test_invalid_transform_stage():
    with pytest.raises(ValueError, match="stage"):
        data.build_transforms("unknown")


def test_too_small_validation_split_is_rejected_instead_of_losing_classes():
    with pytest.raises(ValueError, match="number of classes"):
        data.stratified_split(np.repeat(np.arange(10), 6), validation_fraction=0.1)
