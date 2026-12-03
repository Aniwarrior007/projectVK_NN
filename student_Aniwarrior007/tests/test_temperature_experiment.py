"""Проверки протокола сравнения τ без повторного обучения ResNet."""

import json

import pytest

from experiments import temperature_schedule
from supcon.experiment import make_config


def fake_run(config):
    return {
        "status": "complete", "method": config.method, "seed": config.seed,
        "split_sha256": f"split_{config.split_seed}", "initial_encoder_sha256": f"encoder_{config.seed}",
        "best_validation_accuracy": 0.4 if config.temperature_end is None else 0.3,
        "test": {"accuracy": 0.1 if config.temperature_end is None else 0.9},
        "budget": {"epochs_by_stage": {"pretrain": config.pretrain_epochs, "linear": config.linear_epochs},
                   "encoder_train_views": 100, "trainable_encoder_views": 80},
    }


def test_paired_configs_and_validation_summary(tmp_path, monkeypatch):
    configs = []

    def run(config):
        configs.append(config)
        return fake_run(config)

    monkeypatch.setattr(temperature_schedule, "run_experiment", run)
    config = make_config("smoke", output_dir=str(tmp_path), pretrain_epochs=3, linear_epochs=2)
    result = temperature_schedule.run_temperature_comparison(config, seeds=[42, 43])
    assert len(configs) == 4
    for fixed, dynamic in zip(configs[::2], configs[1::2]):
        assert fixed.seed == dynamic.seed == fixed.split_seed == dynamic.split_seed
        assert fixed.temperature == 0.1 and fixed.temperature_end is None
        assert dynamic.temperature == 0.5 and dynamic.temperature_end == 0.07
        assert fixed.pretrain_epochs == dynamic.pretrain_epochs == 3
        assert fixed.linear_epochs == dynamic.linear_epochs == 2
        assert fixed.batch_sampling == dynamic.batch_sampling
        assert fixed.output_dir != dynamic.output_dir
    assert config.temperature_end is None  # Исходная конфигурация не изменена.
    assert result["primary_metric"] == "best_validation_accuracy"
    # У dynamic выше fake test, но сводка остаётся основанной на validation.
    assert result["validation_summary"]["fixed"]["mean_accuracy"] == 0.4
    assert result["validation_summary"]["dynamic"]["mean_accuracy"] == 0.3
    assert result["validation_summary"]["fixed"]["n_seeds"] == 2
    assert "not directly comparable" in result["loss_note"]
    assert "not used to select" in result["test_note"]
    assert all(pair["same_split"] and pair["same_initial_encoder"] for pair in result["paired_checks"])
    assert json.loads((tmp_path / "comparison.json").read_text()) == result


def test_single_seed_does_not_invent_variance(tmp_path, monkeypatch):
    monkeypatch.setattr(temperature_schedule, "run_experiment", fake_run)
    result = temperature_schedule.run_temperature_comparison(make_config("smoke", output_dir=str(tmp_path)))
    assert result["data_source"] == "synthetic_noise"
    assert result["validation_summary"]["fixed"]["sample_std_accuracy"] is None


@pytest.mark.parametrize("seeds", [[], [42, 42], [-1], [2**32], [True]])
def test_invalid_seeds_fail_before_training(tmp_path, monkeypatch, seeds):
    def unexpected_run(config):
        pytest.fail("invalid input must not start training")

    monkeypatch.setattr(temperature_schedule, "run_experiment", unexpected_run)
    with pytest.raises(ValueError):
        temperature_schedule.run_temperature_comparison(make_config("smoke", output_dir=str(tmp_path)), seeds)


def test_mismatched_pair_is_rejected(tmp_path, monkeypatch):
    def run(config):
        result = fake_run(config)
        if config.temperature_end is not None:
            result["split_sha256"] = "different_split"
        return result

    monkeypatch.setattr(temperature_schedule, "run_experiment", run)
    with pytest.raises(RuntimeError, match="Paired comparison"):
        temperature_schedule.run_temperature_comparison(make_config("smoke", output_dir=str(tmp_path)))
    assert not (tmp_path / "comparison.json").exists()


def test_existing_run_error_propagates(tmp_path, monkeypatch):
    def occupied(config):
        raise FileExistsError("Output already contains a run")

    monkeypatch.setattr(temperature_schedule, "run_experiment", occupied)
    with pytest.raises(FileExistsError):
        temperature_schedule.run_temperature_comparison(make_config("smoke", output_dir=str(tmp_path)))


def test_cli_preserves_mode_and_overrides(tmp_path, monkeypatch):
    seen = []

    def run(config, seeds):
        seen.append((config, seeds))
        return {"validation_summary": {"fixed": {"mean_accuracy": 0.5}}}

    monkeypatch.setattr(temperature_schedule, "run_temperature_comparison", run)
    temperature_schedule.main(["--mode", "quick", "--seeds", "1", "2", "--device", "cpu",
                               "--download", "--pretrain-epochs", "3", "--linear-epochs", "2",
                               "--batch-size", "16", "--output-dir", str(tmp_path)])
    config, seeds = seen[0]
    assert config.mode == "quick" and config.download and config.method == "supcon_out"
    assert (config.pretrain_epochs, config.linear_epochs, config.batch_size) == (3, 2, 16)
    assert seeds == [1, 2]
