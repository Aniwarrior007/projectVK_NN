import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR100

from supcon.data import stratified_split


def read_official_file(directory, name):
    path = Path(directory) / name
    with path.open("rb") as stream:
        return pickle.load(stream, encoding="latin1")


@dataclass
class Records:
    images: np.ndarray
    coarse: np.ndarray
    fine: np.ndarray


def read_records(directory, train):
    raw = read_official_file(directory, "train" if train else "test")
    pixels = np.asarray(raw["data"])
    coarse = np.asarray(raw["coarse_labels"], dtype=np.int64)
    fine = np.asarray(raw["fine_labels"], dtype=np.int64)

    images = pixels.reshape(len(pixels), 3, 32, 32).transpose(0, 2, 3, 1)
    return Records(images, coarse, fine)


def read_cifar(directory):
    directory = Path(directory)
    if not (directory / "train").is_file():
        directory = directory / CIFAR100.base_folder
    train, test = read_records(directory, True), read_records(directory, False)
    meta = read_official_file(directory, "meta")
    return train, test, meta


class CoarseImages(Dataset):

    def __init__(self, records):
        self.images = records.images
        self.labels = records.coarse

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, row):
        return Image.fromarray(self.images[row]), int(self.labels[row])


def select_rows(rows, coarse, per_class, seed):
    rows = np.asarray(rows, dtype=np.int64)
    if per_class is None:
        return np.sort(rows).tolist()
    rng = np.random.default_rng(seed)
    selected = []
    for cls in range(20):
        candidates = rows[coarse[rows] == cls]
        selected.extend(rng.choice(candidates, size=per_class, replace=False))
    return sorted(map(int, selected))


def make_split(train, test, seed, caps):
    train_rows, val_rows = stratified_split(train.coarse, validation_fraction=0.1, seed=seed)
    return {
        "train": select_rows(train_rows, train.coarse, caps[0], seed),
        "val": select_rows(val_rows, train.coarse, caps[1], seed + 1),
        "test": select_rows(range(len(test.coarse)), test.coarse, caps[2], seed + 2),
    }
