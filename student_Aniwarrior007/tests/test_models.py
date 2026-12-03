"""Архитектура, нормализация и градиенты на синтетических RGB-батчах."""

import pytest
import torch
from torch import nn

from supcon.losses import CrossEntropyLoss, SupConLoss
from supcon.models import Encoder, LinearClassifier, ProjectionHead, SupConModel


@pytest.mark.parametrize("backbone, feature_dim", [("resnet18", 512), ("resnet50", 2048)])
def test_cifar_encoder_shapes_and_normalization(backbone, feature_dim):
    encoder = Encoder(backbone).eval()
    network = encoder.network
    assert encoder.feature_dim == feature_dim
    assert network.conv1.kernel_size == (3, 3) and network.conv1.stride == (1, 1)
    assert network.conv1.padding == (1, 1) and network.conv1.bias is None
    assert isinstance(network.maxpool, nn.Identity) and isinstance(network.fc, nn.Identity)
    observed = {}
    handle = network.layer4.register_forward_hook(
        lambda module, inputs, output: observed.update(shape=tuple(output.shape)))
    try:
        with torch.no_grad():
            features = encoder(torch.randn(2, 3, 32, 32))
    finally:
        handle.remove()
    assert observed["shape"] == (2, feature_dim, 4, 4)
    assert features.shape == (2, feature_dim)
    assert torch.isfinite(features).all()
    torch.testing.assert_close(features.norm(dim=1), torch.ones(2))


@pytest.mark.parametrize("feature_dim", [512, 2048])
def test_projection_head_has_one_hidden_layer_and_unit_output(feature_dim):
    head = ProjectionHead(feature_dim)
    assert len(head.layers) == 3
    assert isinstance(head.layers[0], nn.Linear)
    assert isinstance(head.layers[1], nn.ReLU)
    assert isinstance(head.layers[2], nn.Linear)
    assert head.layers[0].in_features == feature_dim
    assert head.layers[0].out_features == feature_dim
    assert head.layers[2].out_features == 128
    features = torch.randn(3, feature_dim, requires_grad=True)
    projections = head(features)
    assert projections.shape == (3, 128)
    torch.testing.assert_close(projections.norm(dim=1), torch.ones(3))
    # Сумма норм была бы константой, поэтому проверяем градиент одного направления.
    projections[:, 0].sum().backward()
    assert torch.isfinite(features.grad).all() and features.grad.abs().sum() > 0
    assert all(parameter.grad is not None for parameter in head.parameters())


def test_projection_custom_dimensions_and_zero_vector_convention():
    head = ProjectionHead(7, projection_dim=5, hidden_dim=9)
    assert head(torch.randn(2, 7)).shape == (2, 5)
    for parameter in head.parameters():
        nn.init.zeros_(parameter)
    projections = head(torch.zeros(2, 7))
    assert torch.equal(projections, torch.zeros(2, 5))


@pytest.mark.parametrize("backbone", ["resnet18", "resnet50"])
def test_supcon_model_forward_backward_and_parameter_update(backbone):
    model = SupConModel(backbone).train()
    views = torch.randn(2, 2, 3, 32, 32)                 # [B=2,V=2,C,H,W]
    labels = torch.tensor([0, 1])
    before_encoder = model.encoder.network.conv1.weight.detach().clone()
    before_head = model.head.layers[-1].weight.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    optimizer.zero_grad()
    projections = model(views.reshape(4, 3, 32, 32))
    assert projections.shape == (4, 128)
    torch.testing.assert_close(projections.norm(dim=1), torch.ones(4))
    loss = SupConLoss(normalize=False)(projections.reshape(2, 2, 128), labels)
    loss.backward()
    assert torch.isfinite(loss)
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    optimizer.step()
    assert not torch.equal(before_encoder, model.encoder.network.conv1.weight)
    assert not torch.equal(before_head, model.head.layers[-1].weight)


@pytest.mark.parametrize("feature_dim", [512, 2048])
@pytest.mark.parametrize("num_classes", [10, 100])
def test_linear_classifier_uses_encoder_dimension_and_raw_logits(feature_dim, num_classes):
    classifier = LinearClassifier(feature_dim, num_classes)
    assert list(classifier.children()) == [classifier.linear]
    features = torch.randn(3, feature_dim)
    torch.testing.assert_close(classifier(features), classifier.linear(features))
    assert classifier(features).shape == (3, num_classes)
    with pytest.raises(ValueError, match="features"):
        classifier(torch.randn(3, 128))                 # проекция не является входом classifier


@pytest.mark.parametrize("backbone", ["resnet18", "resnet50"])
def test_frozen_encoder_keeps_parameters_and_all_bn_buffers(backbone):
    encoder = Encoder(backbone).freeze()
    classifier = LinearClassifier(encoder.feature_dim, 10)
    pipeline = nn.Sequential(encoder, classifier)
    pipeline.train()                                    # не должно разморозить BN encoder
    assert not encoder.training and classifier.training
    assert all(not module.training for module in encoder.modules())
    assert all(not parameter.requires_grad for parameter in encoder.parameters())
    before_encoder = {name: value.clone() for name, value in encoder.state_dict().items()}
    before_classifier = classifier.linear.weight.detach().clone()
    optimizer = torch.optim.SGD(classifier.parameters(), lr=0.1)
    optimizer.zero_grad()
    logits = pipeline(torch.randn(2, 3, 32, 32))         # encoder -> classifier, без head
    CrossEntropyLoss()(logits, torch.tensor([0, 1])).backward()
    optimizer.step()
    assert all(parameter.grad is None for parameter in encoder.parameters())
    for name, value in encoder.state_dict().items():
        assert torch.equal(value, before_encoder[name]), name
    assert not torch.equal(classifier.linear.weight, before_classifier)
    encoder.unfreeze().train()
    assert encoder.training and all(parameter.requires_grad for parameter in encoder.parameters())


def test_parent_supcon_train_keeps_encoder_frozen_and_head_trainable():
    model = SupConModel()
    model.encoder.freeze()
    model.train()
    assert not model.encoder.training and model.head.training
    assert all(parameter.requires_grad for parameter in model.head.parameters())


def test_freeze_discards_stale_gradients_before_old_optimizer_step():
    encoder = Encoder()
    optimizer = torch.optim.SGD(encoder.parameters(), lr=0.1)
    parameter = encoder.network.conv1.weight
    parameter.sum().backward()
    assert parameter.grad is not None
    before = parameter.detach().clone()
    encoder.freeze()
    optimizer.step()
    assert parameter.grad is None and torch.equal(parameter, before)


def test_unfrozen_ce_baseline_updates_encoder():
    encoder = Encoder()
    classifier = LinearClassifier(encoder.feature_dim, 10)
    pipeline = nn.Sequential(encoder, classifier).train()
    optimizer = torch.optim.SGD(pipeline.parameters(), lr=0.01)
    before = encoder.network.conv1.weight.detach().clone()
    optimizer.zero_grad()
    loss = CrossEntropyLoss()(pipeline(torch.randn(2, 3, 32, 32)), torch.tensor([0, 1]))
    loss.backward()
    optimizer.step()
    assert not torch.equal(before, encoder.network.conv1.weight)


def test_encoder_checkpoint_roundtrip(tmp_path):
    encoder = Encoder().eval()
    images = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        expected = encoder(images)
    checkpoint = tmp_path / "encoder.pt"
    torch.save(encoder.state_dict(), checkpoint)
    restored = Encoder().eval()
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    with torch.no_grad():
        torch.testing.assert_close(restored(images), expected)


def test_encoder_normalization_switch_preserves_raw_features():
    normalized = Encoder().eval()
    raw = Encoder(normalize_features=False).eval()
    raw.load_state_dict(normalized.state_dict())
    images = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        raw_features = raw(images)
        torch.testing.assert_close(raw_features, raw.network(images))
        torch.testing.assert_close(normalized(images), torch.nn.functional.normalize(raw_features, dim=-1))
    assert not torch.allclose(raw_features.norm(dim=-1), torch.ones(2))


def test_projection_stays_normalized_when_encoder_normalization_is_disabled():
    model = SupConModel(normalize_encoder=False).eval()
    assert not model.encoder.normalize_features
    with torch.no_grad():
        projection = model(torch.randn(2, 3, 32, 32))
    torch.testing.assert_close(projection.norm(dim=-1), torch.ones(2))


def test_encoder_rejects_non_boolean_normalization_option():
    with pytest.raises(TypeError, match="normalize_features"):
        Encoder(normalize_features="false")


@pytest.mark.parametrize("shape", [(2, 2, 3, 32, 32), (2, 1, 32, 32), (2, 3, 28, 28), (0, 3, 32, 32)])
def test_encoder_rejects_wrong_shapes(shape):
    with pytest.raises(ValueError, match="images"):
        Encoder()(torch.zeros(shape))


@pytest.mark.parametrize("constructor", [lambda: Encoder("unknown"), lambda: ProjectionHead(0),
                                       lambda: ProjectionHead(5, hidden_dim=-1),
                                       lambda: LinearClassifier(5, 0)])
def test_invalid_model_configuration(constructor):
    with pytest.raises(ValueError):
        constructor()
