"""Батчи из P классов по K изображений, без повторов внутри эпохи."""

import torch
from torch.utils.data import Sampler


class BalancedClassBatchSampler(Sampler):
    """Индексы относятся к переданной выборке, а не к исходному CIFAR.

    Каждый батч содержит batch_size / samples_per_class различных классов.
    Неполные группы отбрасываются; для несбалансированных данных могут остаться
    и полные группы доминирующего класса. __len__ не расходует случайные числа.
    Для resume передайте тот же generator в sampler и DataLoader.
    """

    def __init__(self, labels, batch_size, samples_per_class, *, generator=None):
        for name, value in (("batch_size", batch_size), ("samples_per_class", samples_per_class)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        labels = torch.as_tensor(labels)
        if labels.ndim != 1 or labels.numel() == 0 or labels.dtype not in (
            torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
        ):
            raise ValueError("labels must be a nonempty integer sequence")
        if batch_size % samples_per_class:
            raise ValueError("batch_size must be divisible by samples_per_class")
        self.classes_per_batch = batch_size // samples_per_class
        if self.classes_per_batch < 2:
            raise ValueError("Use at least two classes per contrastive batch")
        self.batch_size = batch_size
        self.samples_per_class = samples_per_class
        self.generator = generator
        groups = {}
        for index, label in enumerate(labels.tolist()):
            groups.setdefault(label, []).append(index)
        self.class_indices = list(groups.values())
        counts = [len(indices) // samples_per_class for indices in self.class_indices]
        if sum(count > 0 for count in counts) < self.classes_per_batch:
            raise ValueError("Not enough classes with samples_per_class examples")
        # Для T батчей каждый класс может дать не более T групп. Это ограничение
        # позволяет заранее найти число полных батчей даже при дисбалансе классов.
        low, high = 0, sum(counts) // self.classes_per_batch
        while low < high:
            candidate = (low + high + 1) // 2
            if sum(min(count, candidate) for count in counts) >= candidate * self.classes_per_batch:
                low = candidate
            else:
                high = candidate - 1
        self.num_batches = low
        self.dropped_samples = len(labels) - low * batch_size

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        pools = []
        for indices in self.class_indices:
            order = torch.randperm(len(indices), generator=self.generator).tolist()
            pools.append([indices[index] for index in order])
        remaining = [len(pool) // self.samples_per_class for pool in pools]
        offsets = [0] * len(pools)
        for _ in range(self.num_batches):
            # Сначала берём классы с большим остатком, иначе можно оставить
            # один большой класс без партнёров. При равных остатках выбор случаен.
            tie_order = torch.randperm(len(pools), generator=self.generator).tolist()
            chosen = sorted(tie_order, key=lambda index: -remaining[index])[:self.classes_per_batch]
            batch = []
            for index in chosen:
                start = offsets[index]
                batch.extend(pools[index][start:start + self.samples_per_class])
                offsets[index] += self.samples_per_class
                remaining[index] -= 1
            order = torch.randperm(self.batch_size, generator=self.generator).tolist()
            yield [batch[index] for index in order]
