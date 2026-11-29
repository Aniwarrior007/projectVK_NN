"""Полные стадии, метрики и точный CPU-resume; маленький encoder ускоряет тесты.

Настоящие ResNet проверяются в test_models.py и отдельным CLI smoke-прогоном.
"""

from dataclasses import asdict, replace
import csv
import json

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from supcon import data, experiment, models
from supcon.checkpoint import load_checkpoint
from supcon.evaluation import evaluate_classifier
from supcon.experiment import METHODS, make_config, run_comparison, run_experiment
from supcon.training import build_optimizer_scheduler, select_device


class TinyEncoder(models.Encoder):
    def __init__(self, backbone="resnet18"):
        nn.Module.__init__(self)
        self.backbone = backbone
        self.feature_dim = 8
        self._frozen = False
        self.network = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8),
                                     nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())


@pytest.fixture
def tiny_encoder(monkeypatch):
    monkeypatch.setattr(experiment, "Encoder", TinyEncoder)
    monkeypatch.setattr(models, "Encoder", TinyEncoder)


def assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for name in left:
            assert_nested_equal(left[name], right[name])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_nested_equal(a, b)
    else:
        assert left == right


def without_timing(rows):
    return [{key: value for key, value in row.items() if key not in ("seconds", "validation_seconds")}
             for row in rows]


def test_all_methods_complete_and_comparison_budget(tiny_encoder, tmp_path):
    config = make_config(output_dir=str(tmp_path), device="cpu")
    summary = run_comparison(config)
    assert summary["same_split"] and summary["same_initial_encoder"]
    assert summary["matched_encoder_forward_views"]
    with (tmp_path / "comparison.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["ce_epochs"] == "3" and rows[0]["pretrain_epochs"] == "0"
    assert rows[1]["linear_epochs"] == "1" and rows[1]["data_source"] == "synthetic_noise"
    for result in summary["results"]:
        directory = tmp_path / result["method"]
        checkpoint = load_checkpoint(directory / "last.pt")
        assert checkpoint["status"] == "complete"
        assert set(checkpoint["model"]) == set(checkpoint["best_model"])
        assert not any("head" in key for key in checkpoint["model"])
        assert result["test"]["n_samples"] == 10
        assert sum(map(sum, result["test"]["confusion_matrix"])) == 10
        assert 0 <= result["test"]["accuracy"] <= 1
        assert 0 <= result["test"]["macro_f1"] <= 1
        assert result["budget"]["encoder_train_views"] == 60
        assert (directory / "predictions.csv").exists()
        assert (directory / "best.pt").exists()
        assert (directory / "history.csv").exists()
        history = json.loads((directory / "history.json").read_text())
        if result["method"] == "ce":
            assert result["budget"]["epochs_by_stage"] == {"ce": 3}
            assert result["budget"]["trainable_encoder_views"] == 60
        else:
            assert result["budget"]["epochs_by_stage"] == {"pretrain": 1, "linear": 1}
            assert result["budget"]["trainable_encoder_views"] == 40
            assert history[0]["train_accuracy"] is None and history[0]["val_accuracy"] is None
            pretrain = load_checkpoint(directory / "pretrain.pt")
            for name, value in pretrain["model"].items():
                if name.startswith("encoder."):
                    assert torch.equal(checkpoint["model"][name], value), name


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("stop_after", [1, 3])
def test_resume_matches_uninterrupted_weights_optimizer_rng_and_metrics(tiny_encoder, tmp_path, method, stop_after):
    common = dict(method=method, device="cpu", pretrain_epochs=2, linear_epochs=2)
    full = make_config(output_dir=str(tmp_path / "full"), **common)
    uninterrupted = run_experiment(full)
    partial = replace(full, output_dir=str(tmp_path / "partial"))
    stopped = run_experiment(partial, stop_after_epochs=stop_after)
    assert stopped["status"] == "stopped"
    assert not (tmp_path / "partial/metrics.json").exists()
    resumed = run_experiment(partial, resume=tmp_path / "partial/last.pt")
    full_checkpoint = load_checkpoint(tmp_path / "full/last.pt")
    resumed_checkpoint = load_checkpoint(tmp_path / "partial/last.pt")
    for name in ("model", "best_model", "optimizer", "scheduler", "rng"):
        assert_nested_equal(full_checkpoint[name], resumed_checkpoint[name])
    assert without_timing(full_checkpoint["history"]) == without_timing(resumed_checkpoint["history"])
    for name in ("accuracy", "macro_f1", "confusion_matrix", "loss"):
        assert uninterrupted["test"][name] == resumed["test"][name]


def test_resume_only_checkpoint_into_new_directory(tiny_encoder, tmp_path):
    config = make_config(device="cpu", output_dir=str(tmp_path / "original"), pretrain_epochs=2, linear_epochs=2)
    run_experiment(config, stop_after_epochs=3)           # checkpoint уже линейной стадии
    moved = replace(config, output_dir=str(tmp_path / "new"))
    result = run_experiment(moved, resume=tmp_path / "original/last.pt")
    assert result["status"] == "complete"
    assert (tmp_path / "new/history.json").exists()


def test_completed_checkpoint_exports_artifacts_without_retraining(tiny_encoder, tmp_path):
    config = make_config(device="cpu", output_dir=str(tmp_path / "original"))
    run_experiment(config)
    result = run_experiment(replace(config, output_dir=str(tmp_path / "export")),
                             resume=tmp_path / "original/last.pt")
    assert result["status"] == "complete"
    for name in ("history.csv", "history.json", "predictions.csv", "last.pt", "best.pt", "metrics.json"):
        assert (tmp_path / "export" / name).exists()


def test_best_weights_are_not_a_resume_checkpoint(tiny_encoder, tmp_path):
    config = make_config(device="cpu", output_dir=str(tmp_path))
    run_experiment(config)
    with pytest.raises(ValueError, match="inference-only"):
        run_experiment(config, resume=tmp_path / "best.pt")


@pytest.mark.parametrize("field,value", [("seed", 9), ("backbone", "resnet50"),
                                         ("pretrain_epochs", 5), ("batch_size", 5)])
def test_resume_rejects_changed_training_or_data_horizon(tiny_encoder, tmp_path, field, value):
    config = make_config(device="cpu", output_dir=str(tmp_path))
    run_experiment(config, stop_after_epochs=1)
    with pytest.raises(ValueError, match="config differs"):
        run_experiment(replace(config, **{field: value}), resume=tmp_path / "last.pt")


def test_test_set_only_read_at_final_evaluation_and_completed_resume_is_idempotent(tiny_encoder, tmp_path, monkeypatch):
    original = experiment.prepare_data
    accesses = []

    class CountedDataset(torch.utils.data.Dataset):
        def __init__(self, dataset):
            self.dataset = dataset

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, index):
            accesses.append(index)
            return self.dataset[index]

    def prepare(config):
        loaders, classes, split = original(config)
        loaders["test"] = DataLoader(CountedDataset(loaders["test"].dataset), batch_size=config.batch_size,
                                     generator=torch.Generator().manual_seed(config.seed + 3))
        return loaders, classes, split

    monkeypatch.setattr(experiment, "prepare_data", prepare)
    config = make_config(device="cpu", output_dir=str(tmp_path))
    run_experiment(config, stop_after_epochs=1)
    assert not accesses
    result = run_experiment(config, resume=tmp_path / "last.pt")
    assert len(accesses) == result["test"]["n_samples"]
    run_experiment(config, resume=tmp_path / "last.pt")
    assert len(accesses) == result["test"]["n_samples"]


def test_metrics_known_predictions_and_weighted_loss():
    logits = torch.tensor([[3.0, 0.0, 0.0], [2.0, 1.0, 0.0],
                           [0.0, 3.0, 0.0], [0.0, 2.0, 1.0]])
    targets = torch.tensor([0, 1, 1, 2])
    model = nn.Identity().train()
    result = evaluate_classifier(model, DataLoader(TensorDataset(logits, targets), batch_size=3),
                                  torch.device("cpu"), 3)
    assert not model.training
    assert result["accuracy"] == 0.5
    assert result["macro_f1"] == pytest.approx(7 / 18)
    assert result["confusion_matrix"] == [[1, 0, 0], [1, 1, 0], [0, 1, 0]]
    assert result["loss"] == pytest.approx(torch.nn.functional.cross_entropy(logits, targets).item())


def test_warmup_and_cosine_are_step_based():
    parameter = nn.Parameter(torch.ones(1))
    optimizer, scheduler = build_optimizer_scheduler([parameter], learning_rate=1.0, momentum=0.9,
        weight_decay=0.0, total_steps=5, warmup_steps=2, min_lr_ratio=0.01)
    rates = []
    for step in range(5):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert rates == pytest.approx([0.5, 1.0, 1.0, 0.505, 0.01])


def test_device_selection_and_unavailable_explicit_devices(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert select_device("auto").type == "cpu"
    with pytest.raises(RuntimeError, match="CUDA"):
        select_device("cuda")
    with pytest.raises(RuntimeError, match="MPS"):
        select_device("mps")


def test_existing_run_is_not_overwritten(tiny_encoder, tmp_path):
    config = make_config(output_dir=str(tmp_path), device="cpu")
    run_experiment(config, stop_after_epochs=1)
    with pytest.raises(FileExistsError):
        run_experiment(config)


def test_explicit_ce_epochs_mark_unmatched_budget(tiny_encoder, tmp_path):
    summary = run_comparison(make_config(output_dir=str(tmp_path), device="cpu", ce_epochs=1))
    assert not summary["matched_encoder_forward_views"]


def test_presets_and_invalid_configuration():
    assert make_config("quick").train_samples == 5000
    assert make_config("full").resolved_ce_epochs == 500
    with pytest.raises(ValueError):
        make_config("quick", dataset="cifar100").validate()
    with pytest.raises(ValueError):
        make_config(temperature=0).validate()


@pytest.mark.parametrize("mode", ["quick", "full"])
def test_real_dataset_paths_with_local_cifar_standin(tiny_encoder, monkeypatch, tmp_path, mode):
    class LocalCIFAR(experiment.SyntheticImages):
        def __init__(self, root, train=True, transform=None, download=False):
            assert not download
            super().__init__(100 if train else 20, 10, offset=0 if train else 1_000_000,
                             transform=transform)

    monkeypatch.setattr(data.datasets, "CIFAR10", LocalCIFAR)
    config = make_config(mode, output_dir=str(tmp_path), device="cpu", train_samples=20,
                         validation_samples=10, test_samples=10, batch_size=10,
                         pretrain_epochs=1, linear_epochs=1)
    result = run_experiment(config)
    assert result["status"] == "complete" and result["data_source"] == "cifar10"
    assert result["test"]["n_samples"] == 10
    assert result["budget"]["encoder_train_views"] == 60
