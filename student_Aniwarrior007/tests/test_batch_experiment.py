from dataclasses import asdict
import json

import pytest

from experiments import batch_composition
from supcon.experiment import make_config


def test_comparison_changes_only_sampling_and_keeps_each_seed_paired(tmp_path, monkeypatch):
    calls = []

    def fake_run(config):
        calls.append(config)
        return {"seed": config.seed, "method": config.method, "data_source": "synthetic_noise",
                "best_validation_accuracy": 0.1, "split_sha256": "same-split",
                "initial_encoder_sha256": f"initial-{config.seed}",
                "test": {"accuracy": 0.1, "macro_f1": 0.02},
                "budget": {"encoder_train_views": 60, "trainable_encoder_views": 40,
                           "optimizer_steps": 4, "seconds": 1.0}}

    monkeypatch.setattr(batch_composition, "run_experiment", fake_run)
    config = make_config("smoke", output_dir=str(tmp_path), batch_size=10)
    result = batch_composition.run_batch_composition(config, [42, 43], 2)
    assert len(calls) == 4
    for random, balanced in (calls[:2], calls[2:]):
        first, second = asdict(random), asdict(balanced)
        for field in ("batch_sampling", "output_dir"):
            first.pop(field)
            second.pop(field)
        assert first == second
    assert all(row["same_split"] and row["same_initial_encoder"] and row["same_forward_views"]
               for row in result["paired_checks"])
    saved = json.loads((tmp_path / "comparison.json").read_text())
    assert saved["selection_metric"] == "best_validation_accuracy"
    assert (tmp_path / "comparison.png").stat().st_size > 1000
    assert len((tmp_path / "comparison.csv").read_text().splitlines()) == 5


@pytest.mark.parametrize("seeds,group_size", [([], 2), ([42, 42], 2), ([42], 3), ([42], 10)])
def test_invalid_protocol_fails_before_training(tmp_path, monkeypatch, seeds, group_size):
    def unexpected_training(config):
        pytest.fail("Invalid protocol must not start training")
    monkeypatch.setattr(batch_composition, "run_experiment", unexpected_training)
    config = make_config("smoke", output_dir=str(tmp_path))
    with pytest.raises(ValueError):
        batch_composition.run_batch_composition(config, seeds, group_size)
