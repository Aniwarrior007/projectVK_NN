"""Реальная сверка с оригиналом; сеть во время pytest не используется."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from supcon.losses import SupConLoss


@pytest.fixture(scope="module")
def author_loss_class():
    root = Path(__file__).resolve().parents[1]
    source = root / "outputs/reference/author_losses.py"
    if not source.exists():
        pytest.skip("Run python -m scripts.fetch_author_reference to enable pinned-author comparison")
    metadata = json.loads((root / "docs/author_reference.json").read_text())
    assert hashlib.sha256(source.read_bytes()).hexdigest() == metadata["sha256"]
    spec = importlib.util.spec_from_file_location("supcontrast_author_reference", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SupConLoss


@pytest.mark.author
@pytest.mark.parametrize("temperature, base_temperature", [(0.07, 0.07), (0.1, 0.07), (0.3, 0.1)])
@pytest.mark.parametrize("n_views, supervised", [(1, True), (2, False), (2, True), (3, False), (3, True)])
def test_original_author_values_and_gradients(author_loss_class, temperature, base_temperature, n_views, supervised):
    generator = torch.Generator().manual_seed(315)
    features = F.normalize(torch.randn(4, n_views, 5, generator=generator, dtype=torch.float64), dim=-1)
    features.requires_grad_()
    labels = torch.tensor([0, 0, 1, 1]) if supervised else None
    ours = SupConLoss(temperature, normalize=False)(features, labels)
    author = author_loss_class(temperature=temperature, base_temperature=base_temperature,
                              contrast_mode="all")(features, labels)
    scaled_ours = ours * (temperature / base_temperature)
    # Разный порядок views и редукций даёт небольшую погрешность округления.
    torch.testing.assert_close(scaled_ours, author, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(torch.autograd.grad(scaled_ours, features)[0],
                               torch.autograd.grad(author, features)[0], rtol=1e-10, atol=1e-10)


@pytest.mark.author
def test_explicit_difference_in_missing_positive_reduction(author_loss_class):
    features = F.normalize(torch.tensor([[[1.0, 0.0]], [[0.2, 1.0]], [[-1.0, 0.1]]],
                                        dtype=torch.float64), dim=-1)
    labels = torch.tensor([0, 0, 1])
    ours = SupConLoss(0.1, normalize=False, no_positive="skip")(features, labels)
    author = author_loss_class(temperature=0.1, base_temperature=0.1)(features, labels)
    # Автор присваивает ноль строке без позитивов и делит на все M=3 anchors.
    # Мы при skip делим на K=2 допустимых anchors. Это документированное отличие.
    torch.testing.assert_close(ours * (2 / 3), author, rtol=1e-7, atol=1e-8)
