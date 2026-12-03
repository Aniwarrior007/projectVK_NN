"""Независимый поиск соседей, воспроизводимые ничьи и отсутствие утечки split."""

import math

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.evaluate_neighbors import (build_evaluation_loaders, initial_retrieval_features,
                                        validate_evaluation_split)
from supcon.neighbors import (classification_metrics, collect_features, nearest_neighbors,
                              predict_knn, select_k_on_validation)


def reference_neighbors(queries, bank, k):
    scores, indices = [], []
    for query in queries.tolist():
        distances = []
        for index, vector in enumerate(bank.tolist()):
            dot = sum(a * b for a, b in zip(query, vector))
            norm = math.sqrt(sum(x * x for x in query) * sum(x * x for x in vector))
            distances.append((dot / norm, index))
        chosen = sorted(distances, key=lambda pair: (-pair[0], pair[1]))[:k]
        scores.append([pair[0] for pair in chosen])
        indices.append([pair[1] for pair in chosen])
    return torch.tensor(scores, dtype=torch.float64), torch.tensor(indices)


@pytest.mark.parametrize("query_chunk,bank_chunk", [(1, 1), (2, 3), (10, 10)])
def test_chunked_search_matches_independent_loop(query_chunk, bank_chunk):
    bank = torch.tensor([[2., 0.], [1., 1.], [0., 1.], [-1., 0.], [2., 0.]], dtype=torch.float64)
    queries = torch.tensor([[1., 0.], [0., 2.], [-1., 1.]], dtype=torch.float64)
    actual_scores, actual_indices = nearest_neighbors(queries, bank, 3,
        query_chunk_size=query_chunk, bank_chunk_size=bank_chunk)
    expected_scores, expected_indices = reference_neighbors(queries, bank, 3)
    torch.testing.assert_close(actual_scores, expected_scores)
    assert torch.equal(actual_indices, expected_indices)


def test_explicit_self_exclusion_and_eligible_k():
    bank = torch.eye(3)
    _, indices = nearest_neighbors(bank, bank, 2, exclude_bank_indices=torch.arange(3), bank_chunk_size=1)
    assert all(row not in indices[row].tolist() for row in range(3))
    with pytest.raises(ValueError, match="eligible"):
        nearest_neighbors(bank, bank, 3, exclude_bank_indices=torch.arange(3))


def test_class_vote_tie_chooses_smallest_label():
    bank = torch.tensor([[1., 0.], [0.8, 0.2]])
    prediction = predict_knn(torch.tensor([[1., 0.]]), bank, torch.tensor([2, 1]), 2)
    assert prediction.tolist() == [1]


def test_k_selected_on_validation_and_smallest_k_breaks_tie():
    bank = torch.tensor([[1., 0.], [0.9, 0.1], [-1., 0.], [-0.9, -0.1]])
    labels = torch.tensor([0, 0, 1, 1])
    validation = torch.tensor([[1., 0.], [-1., 0.]])
    selected, rows = select_k_on_validation(bank, labels, validation, torch.tensor([0, 1]), [3, 1], 2)
    assert selected == 1
    assert all(row["accuracy"] == 1 for row in rows)


def test_collect_features_preserves_modes_weights_batchnorm_and_gradients():
    encoder = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3), nn.ReLU())
    encoder.train()
    encoder[0].eval()  # Проверяем восстановление смешанного режима.
    modes = [module.training for module in encoder.modules()]
    state = {name: tensor.clone() for name, tensor in encoder.state_dict().items()}
    for parameter in encoder.parameters():
        parameter.grad = torch.ones_like(parameter)
    images, labels = torch.randn(5, 4), torch.tensor([0, 1, 0, 1, 0])
    vectors, actual_labels = collect_features(encoder, DataLoader(TensorDataset(images, labels), batch_size=2))
    assert vectors.shape == (5, 3) and not vectors.requires_grad
    assert torch.equal(labels, actual_labels)
    assert modes == [module.training for module in encoder.modules()]
    for name, tensor in encoder.state_dict().items():
        assert torch.equal(tensor, state[name])
    assert all(torch.equal(p.grad, torch.ones_like(p)) for p in encoder.parameters())


def test_modes_restored_after_encoder_error():
    class Broken(nn.Module):
        def forward(self, inputs):
            raise RuntimeError("Intentional")
    encoder = Broken().train()
    with pytest.raises(RuntimeError, match="Intentional"):
        collect_features(encoder, [(torch.ones(1, 2), torch.tensor([0]))])
    assert encoder.training


def test_bank_and_validation_must_not_share_source_images():
    split = {"train_indices": [0, 1], "validation_indices": [1, 2], "test_indices": [0]}
    with pytest.raises(ValueError, match="overlaps"):
        validate_evaluation_split(split, 3, 1)
    split["validation_indices"] = [2]
    validate_evaluation_split(split, 3, 1)  # Test — другая выборка; её индекс 0 допустим.
    split["train_indices"] = [0, 0]
    with pytest.raises(ValueError, match="duplicate"):
        validate_evaluation_split(split, 3, 1)


def test_smoke_bank_uses_eval_transforms_and_saved_indices():
    config = {"dataset": "cifar10", "mode": "smoke"}
    split = {"train_indices": list(range(20)), "validation_indices": list(range(20, 30)),
             "test_indices": list(range(10))}
    loaders, _, _ = build_evaluation_loaders(config, split, batch_size=5)
    first = next(iter(loaders["bank"]))
    second = next(iter(loaders["bank"]))
    assert first[0].shape == (5, 3, 32, 32)
    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], torch.arange(5))


@pytest.mark.parametrize("k", [0, -1, True, 4])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        nearest_neighbors(torch.ones(1, 2), torch.ones(3, 2), k)


def test_nonfinite_inputs_and_metrics_validation():
    with pytest.raises(ValueError, match="finite"):
        nearest_neighbors(torch.tensor([[float("nan"), 0.]]), torch.ones(2, 2), 1)
    with pytest.raises(ValueError):
        classification_metrics(torch.tensor([0]), torch.tensor([2]), 2)
    metrics = classification_metrics(torch.tensor([0, 1, 1]), torch.tensor([0, 0, 1]), 2)
    assert metrics["confusion_matrix"] == [[1, 0], [1, 1]]


def test_initial_illustration_uses_same_bank_first_three_queries_and_restores_rng(monkeypatch):
    import scripts.evaluate_neighbors as script

    class TinyEncoder(nn.Module):
        def __init__(self, backbone, **options):
            super().__init__()
            self.layer = nn.Linear(2, 2)

        def forward(self, inputs):
            return self.layer(inputs)

        def freeze(self):
            return self.eval().requires_grad_(False)

    monkeypatch.setattr(script, "Encoder", TinyEncoder)
    observed_sizes = []

    def collect(model, loader, device):
        assert not model.training and not any(p.requires_grad for p in model.parameters())
        observed_sizes.append(len(loader.dataset))
        return collect_features(model, loader, device)

    monkeypatch.setattr(script, "collect_features", collect)
    bank = TensorDataset(torch.arange(12, dtype=torch.float32).reshape(6, 2), torch.arange(6))
    test = TensorDataset(torch.arange(20, dtype=torch.float32).reshape(10, 2), torch.arange(10))
    loaders = {"bank": DataLoader(bank, batch_size=2), "test": DataLoader(test, batch_size=2)}
    config = {"seed": 7, "backbone": "resnet18"}
    rng = torch.get_rng_state().clone()
    features, queries = initial_retrieval_features(config, loaders, "cpu")
    assert torch.equal(torch.get_rng_state(), rng)
    assert observed_sizes == [6, 3]
    assert features.shape == (6, 2) and queries.shape == (3, 2)
    again_features, again_queries = initial_retrieval_features(config, loaders, "cpu")
    torch.testing.assert_close(features, again_features)
    torch.testing.assert_close(queries, again_queries)
