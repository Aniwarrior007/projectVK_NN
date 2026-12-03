from collections import Counter

import pytest
import torch

from supcon.samplers import BalancedClassBatchSampler


def test_class_counts_and_no_repeated_images():
    labels = [label for label in range(10) for _ in range(20)]
    sampler = BalancedClassBatchSampler(labels, 20, 4, generator=torch.Generator().manual_seed(7))
    batches = list(sampler)
    assert len(batches) == len(sampler) == 10
    indices = [index for batch in batches for index in batch]
    assert len(set(indices)) == len(indices) == len(labels)
    for batch in batches:
        assert sorted(Counter(labels[index] for index in batch).values()) == [4] * 5


@pytest.mark.parametrize("counts", [[21, 21, 21], [100, 4, 4], [4, 4, 4, 4, 2], [15, 11, 9, 7]])
def test_imbalanced_groups_have_predictable_length(counts):
    labels = [label for label, count in enumerate(counts) for _ in range(count)]
    sampler = BalancedClassBatchSampler(labels, 4, 2, generator=torch.Generator().manual_seed(3))
    batches = list(sampler)
    indices = [index for batch in batches for index in batch]
    assert len(batches) == len(sampler)
    assert sampler.dropped_samples == len(labels) - len(indices)
    assert len(set(indices)) == len(indices)
    assert all(sorted(Counter(labels[index] for index in batch).values()) == [2, 2] for batch in batches)


def test_length_does_not_consume_rng_and_epoch_can_resume():
    generator = torch.Generator().manual_seed(19)
    sampler = BalancedClassBatchSampler([0] * 20 + [1] * 20 + [2] * 20, 6, 2, generator=generator)
    state = generator.get_state().clone()
    len(sampler)
    assert torch.equal(generator.get_state(), state)
    first_epoch = list(sampler)
    next_state = generator.get_state().clone()
    next_epoch = list(sampler)
    generator.set_state(next_state)
    assert list(sampler) == next_epoch
    assert next_epoch != first_epoch


@pytest.mark.parametrize("labels,batch_size,group_size", [
    ([], 4, 2), ([0.0, 1.0], 2, 1), ([0, 0, 1, 1], 3, 2),
    ([0, 0, 1, 1], 4, 4), ([0, 0, 1], 4, 2), ([0, 1], True, 1),
])
def test_invalid_sampler_inputs(labels, batch_size, group_size):
    with pytest.raises(ValueError):
        BalancedClassBatchSampler(labels, batch_size, group_size)
