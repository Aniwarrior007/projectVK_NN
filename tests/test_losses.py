"""Проверки формул, градиентов, инвариантов и вырожденных случаев."""

import math

import pytest
import torch
from torch.nn import functional as F

from supcon.losses import (
    CrossEntropyLoss, SimCLRLoss, SupConInLoss, SupConLoss,
    build_contrastive_masks, contrastive_loss, cosine_similarity,
    l2_normalize, pairwise_cosine_similarity,
)
from supcon.losses_reference import contrastive_loss_reference, cross_entropy_reference


def random_features(shape=(4, 2, 5), *, seed=17, dtype=torch.float64):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=dtype)


@pytest.mark.parametrize("formulation", ["out", "in"])
@pytest.mark.parametrize("n_views", [1, 2, 3])
@pytest.mark.parametrize("labels", [None, torch.tensor([0, 0, 1, 1])])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_value_and_gradient_match_independent_loops(formulation, n_views, labels, reduction):
    features = random_features((4, n_views, 5)).requires_grad_()
    options = dict(formulation=formulation, reduction=reduction, no_positive="skip", temperature=0.23)
    actual = contrastive_loss(features, labels, **options)
    expected = contrastive_loss_reference(features, labels, **options)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    actual_gradient, = torch.autograd.grad(actual.sum(), features)
    expected_gradient, = torch.autograd.grad(expected.sum(), features)
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("loss_class", [SupConLoss, SupConInLoss, SimCLRLoss])
def test_finite_difference_gradcheck(loss_class):
    features = random_features((3, 2, 3)).requires_grad_()
    criterion = loss_class(temperature=0.3)
    labels = torch.tensor([0, 0, 1])
    function = criterion if loss_class is SimCLRLoss else lambda values: criterion(values, labels)
    assert torch.autograd.gradcheck(function, (features,), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_l2_normalization_and_cosine_geometry():
    vectors = torch.tensor([[3.0, 4.0], [0.0, 2.0], [-3.0, -4.0]], dtype=torch.float64)
    normalized = l2_normalize(vectors)
    torch.testing.assert_close(normalized[0], torch.tensor([0.6, 0.8], dtype=torch.float64))
    torch.testing.assert_close(normalized.norm(dim=-1), torch.ones(3, dtype=torch.float64))
    similarities = pairwise_cosine_similarity(vectors)
    expected = torch.tensor([[1.0, 0.8, -1.0], [0.8, 1.0, -0.8], [-1.0, -0.8, 1.0]], dtype=torch.float64)
    torch.testing.assert_close(similarities, expected)
    torch.testing.assert_close(cosine_similarity(vectors[0], vectors[1]), expected[0, 1])
    torch.testing.assert_close(similarities, similarities.T)


def test_l2_normalization_gradient_and_large_inputs():
    vectors = random_features((3, 4)).requires_grad_()
    assert torch.autograd.gradcheck(l2_normalize, (vectors,))
    huge = torch.tensor([[3e30, 4e30]], requires_grad=True)
    normalized = l2_normalize(huge)
    torch.testing.assert_close(normalized, torch.tensor([[0.6, 0.8]]))
    normalized.sum().backward()
    assert torch.isfinite(huge.grad).all()


def test_positive_and_negative_masks_exclude_self():
    positive, negative = build_contrastive_masks(3, 2, torch.tensor([0, 0, 1]))
    assert positive.shape == (6, 6) and positive.dtype is torch.bool
    assert positive[0].nonzero().flatten().tolist() == [1, 2, 3]
    assert negative[0].nonzero().flatten().tolist() == [4, 5]
    assert positive[4].nonzero().flatten().tolist() == [5]
    assert positive.sum(1).tolist() == [3, 3, 3, 3, 1, 1]
    assert not positive.diagonal().any() and not negative.diagonal().any()
    assert not (positive & negative).any()
    assert torch.equal(positive | negative, ~torch.eye(6, dtype=torch.bool))


def test_simclr_mask_uses_image_identity():
    positive, _ = build_contrastive_masks(3, 3)
    assert positive[0].nonzero().flatten().tolist() == [1, 2]
    assert positive[3].nonzero().flatten().tolist() == [4, 5]


@pytest.mark.parametrize("loss_class", [SupConLoss, SupConInLoss, SimCLRLoss])
@pytest.mark.parametrize("temperature", [0.01, 0.3, 2.0])
def test_hand_computed_four_orthogonal_views(loss_class, temperature):
    # У каждого anchor: один позитив с cosine=0, негативы с cosine=-1 и 0.
    features = torch.tensor([[[1.0, 0.0], [0.0, 1.0]],
                             [[-1.0, 0.0], [0.0, -1.0]]], dtype=torch.float64)
    criterion = loss_class(temperature)
    actual = criterion(features) if loss_class is SimCLRLoss else criterion(features, torch.tensor([0, 1]))
    expected = math.log(2.0 + math.exp(-1.0 / temperature))
    assert actual.item() == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("n_views", [2, 3])
@pytest.mark.parametrize("formulation", ["out", "in"])
def test_object_and_label_permutation_preserves_loss_and_gradients(n_views, formulation):
    features = random_features((4, n_views, 5)).requires_grad_()
    labels = torch.tensor([9, 9, 2, 4])
    permutation = torch.tensor([2, 0, 3, 1])
    original = contrastive_loss(features, labels, formulation=formulation)
    permuted = contrastive_loss(features[permutation], labels[permutation], formulation=formulation)
    torch.testing.assert_close(original, permuted)
    original_gradient, = torch.autograd.grad(original, features)
    permuted_gradient, = torch.autograd.grad(permuted, features)
    torch.testing.assert_close(original_gradient, permuted_gradient)


@pytest.mark.parametrize("formulation", ["out", "in"])
def test_independent_view_permutations(formulation):
    features = random_features((4, 3, 5))
    labels = torch.tensor([0, 0, 1, 2])
    permuted = features.clone()
    permuted[0] = features[0, [2, 0, 1]]
    permuted[2] = features[2, [1, 2, 0]]
    torch.testing.assert_close(contrastive_loss(features, labels, formulation=formulation),
                               contrastive_loss(permuted, labels, formulation=formulation))


@pytest.mark.parametrize("n_views", [1, 2])
def test_formulas_match_with_one_positive(n_views):
    features = random_features((4, n_views, 5)).requires_grad_()
    labels = torch.tensor([0, 0, 1, 1]) if n_views == 1 else torch.arange(4)
    outside = SupConLoss()(features, labels)
    inside = SupConInLoss()(features, labels)
    torch.testing.assert_close(outside, inside)
    torch.testing.assert_close(torch.autograd.grad(outside, features)[0],
                               torch.autograd.grad(inside, features)[0])


@pytest.mark.parametrize("n_views", [2, 3])
def test_no_labels_is_simclr_outside_log(n_views):
    features = random_features((4, n_views, 5))
    simclr = SimCLRLoss()(features)
    torch.testing.assert_close(SupConLoss()(features), simclr)
    torch.testing.assert_close(SupConLoss()(features, torch.arange(4)), simclr)
    if n_views == 2:
        torch.testing.assert_close(SupConInLoss()(features), simclr)


def test_jensen_inequality_and_strict_difference_for_multiple_positives():
    features = random_features()
    labels = torch.tensor([0, 0, 1, 1])
    outside = SupConLoss(reduction="none")(features, labels)
    inside = SupConInLoss(reduction="none")(features, labels)
    assert torch.all(inside <= outside + 1e-12)
    assert (outside - inside).max() > 0.01


@pytest.mark.parametrize("formulation", ["out", "in"])
@pytest.mark.parametrize("n_views", [1, 2, 3])
def test_identical_vectors_have_known_loss(formulation, n_views):
    features = torch.ones(3, n_views, 4, dtype=torch.float64)
    loss = contrastive_loss(features, torch.tensor([0, 0, 0]), formulation=formulation)
    assert loss.item() == pytest.approx(math.log(3 * n_views - 1), abs=1e-12)


def test_inside_log_all_positive_batch_has_constant_loss_and_zero_gradient():
    features = random_features().requires_grad_()
    loss = SupConInLoss()(features, torch.zeros(4, dtype=torch.long))
    assert loss.item() == pytest.approx(math.log(7), abs=1e-12)
    gradient, = torch.autograd.grad(loss, features)
    torch.testing.assert_close(gradient, torch.zeros_like(gradient), atol=1e-12, rtol=0)


@pytest.mark.parametrize("formulation", ["out", "in"])
def test_no_positive_policy_and_valid_anchor_mean(formulation):
    features = random_features((4, 1, 5)).requires_grad_()
    labels = torch.tensor([0, 0, 1, 2])
    with pytest.raises(ValueError, match="no positive"):
        contrastive_loss(features, labels, formulation=formulation)
    options = dict(formulation=formulation, no_positive="skip")
    values = contrastive_loss(features, labels, reduction="none", **options)
    mean = contrastive_loss(features, labels, **options)
    total = contrastive_loss(features, labels, reduction="sum", **options)
    assert torch.equal(values[2:], torch.zeros(2, dtype=features.dtype))
    torch.testing.assert_close(mean, values[:2].mean())
    torch.testing.assert_close(total, values[:2].sum())
    reference = contrastive_loss_reference(features, labels, **options)
    torch.testing.assert_close(mean, reference)
    gradient, = torch.autograd.grad(mean, features)
    reference_gradient, = torch.autograd.grad(reference, features)
    torch.testing.assert_close(gradient, reference_gradient)
    # Пропущенный anchor всё ещё негатив, поэтому может получить градиент.
    assert gradient[2:].abs().sum() > 0
    assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("formulation", ["out", "in"])
@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_all_anchors_without_positives_return_graph_connected_zero(formulation, batch_size, reduction):
    features = random_features((batch_size, 1, 3)).requires_grad_()
    with pytest.raises(ValueError, match="no positive"):
        contrastive_loss(features, formulation=formulation)
    loss = contrastive_loss(features, formulation=formulation, no_positive="skip", reduction=reduction)
    assert loss.requires_grad and (loss == 0).all()
    assert loss.shape == ((batch_size,) if reduction == "none" else ())
    loss.sum().backward()
    assert torch.equal(features.grad, torch.zeros_like(features))


@pytest.mark.parametrize("loss_class", [SupConLoss, SupConInLoss, SimCLRLoss])
def test_single_image_two_views_zero_without_negatives(loss_class):
    features = random_features((1, 2, 3)).requires_grad_()
    loss = loss_class()(features)
    assert loss.item() == pytest.approx(0.0, abs=1e-12)
    loss.backward()
    torch.testing.assert_close(features.grad, torch.zeros_like(features))


@pytest.mark.parametrize("formulation", ["out", "in"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_logsumexp_stable_at_low_temperature(formulation, dtype):
    features = random_features(dtype=dtype).requires_grad_()
    loss = contrastive_loss(features, torch.tensor([0, 0, 1, 2]), temperature=1e-6, formulation=formulation)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(features.grad).all()


@pytest.mark.parametrize("formulation", ["out", "in"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_promoted_to_float32(formulation, dtype):
    features = random_features(dtype=dtype).requires_grad_()
    labels = torch.tensor([0, 0, 1, 2])
    # При tau=0.1 конечны и результат, и градиенты, возвращаемые в исходном dtype.
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = contrastive_loss(features, labels, formulation=formulation)
    expected = contrastive_loss(features.detach().float(), labels, formulation=formulation)
    assert loss.dtype == torch.float32
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(features.grad).all()


@pytest.mark.parametrize("formulation", ["out", "in"])
def test_zero_vectors_have_finite_values_and_gradients(formulation):
    features = torch.zeros(3, 2, 4, dtype=torch.float64, requires_grad=True)
    loss = contrastive_loss(features, torch.tensor([0, 0, 1]), formulation=formulation)
    assert loss.item() == pytest.approx(math.log(5))
    reference = contrastive_loss_reference(features, torch.tensor([0, 0, 1]), formulation=formulation)
    torch.testing.assert_close(loss, reference)
    reference_gradient, = torch.autograd.grad(reference, features)
    loss.backward()
    assert torch.isfinite(features.grad).all()
    torch.testing.assert_close(features.grad, reference_gradient)
    assert torch.equal(l2_normalize(features), features)


def test_tiny_vectors_follow_eps_convention():
    vectors = torch.tensor([[1e-14, 0.0]], dtype=torch.float64, requires_grad=True)
    normalized = l2_normalize(vectors)
    torch.testing.assert_close(normalized, torch.tensor([[0.01, 0.0]], dtype=torch.float64))
    normalized.sum().backward()
    assert torch.isfinite(vectors.grad).all()


def test_noncontiguous_input_and_already_normalized_input():
    features = random_features((4, 5, 2)).transpose(1, 2)
    assert not features.is_contiguous()
    labels = torch.tensor([-3, -3, 9, 2])
    normalized = F.normalize(features, dim=-1)
    for formulation in ("out", "in"):
        torch.testing.assert_close(contrastive_loss(features, labels, formulation=formulation),
                                   contrastive_loss(normalized, labels, formulation=formulation, normalize=False))


@pytest.mark.parametrize("temperature", [0, -0.1, float("nan"), float("inf"), True])
@pytest.mark.parametrize("loss_class", [SupConLoss, SupConInLoss, SimCLRLoss])
def test_invalid_temperature(temperature, loss_class):
    with pytest.raises(ValueError, match="temperature"):
        loss_class(temperature)


@pytest.mark.parametrize("shape", [(4, 5), (2, 2, 3, 4), (0, 2, 3), (2, 0, 3), (2, 2, 0)])
def test_invalid_feature_shape(shape):
    with pytest.raises(ValueError, match="shape"):
        SupConLoss()(torch.empty(shape))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_features_rejected(value):
    features = random_features()
    features[0, 0, 0] = value
    with pytest.raises(ValueError, match="finite"):
        SupConLoss()(features)


@pytest.mark.parametrize("labels", [torch.tensor([0]), torch.zeros(4, 1), torch.zeros(4)])
def test_invalid_label_shape_or_dtype(labels):
    with pytest.raises((ValueError, TypeError)):
        SupConLoss()(random_features(), labels)


@pytest.mark.parametrize("options", [dict(formulation="bad"), dict(reduction="bad"),
                                    dict(no_positive="bad"), dict(normalize="yes")])
def test_invalid_options(options):
    with pytest.raises((ValueError, TypeError)):
        contrastive_loss(random_features(), **options)


def test_integer_features_rejected():
    with pytest.raises(TypeError, match="floating"):
        SupConLoss()(torch.ones(2, 2, 3, dtype=torch.long))


def test_unrepresentable_logits_raise_instead_of_returning_nan():
    with pytest.raises(FloatingPointError, match="overflow"):
        SupConLoss(temperature=1e-300)(random_features(dtype=torch.float32))


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_cross_entropy_value_and_gradient_match_independent_loop(reduction):
    logits = random_features((4, 3)).requires_grad_()
    targets = torch.tensor([0, 1, 2, 1])
    actual = CrossEntropyLoss(reduction)(logits, targets)
    expected = cross_entropy_reference(logits, targets, reduction)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual, F.cross_entropy(logits, targets, reduction=reduction))
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), logits)[0],
                               torch.autograd.grad(expected.sum(), logits)[0])


def test_cross_entropy_gradcheck_permutation_and_large_logits():
    logits = random_features((3, 4)).requires_grad_()
    targets = torch.tensor([0, 2, 1])
    criterion = CrossEntropyLoss()
    assert torch.autograd.gradcheck(lambda values: criterion(values, targets), (logits,))
    permutation = torch.tensor([2, 0, 1])
    torch.testing.assert_close(criterion(logits, targets), criterion(logits[permutation], targets[permutation]))
    huge = torch.tensor([[1e5, -1e5], [1e5, 1e5]], requires_grad=True)
    loss = criterion(huge, torch.tensor([1, 0]))
    torch.testing.assert_close(loss, cross_entropy_reference(huge, torch.tensor([1, 0])))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(huge.grad).all()


@pytest.mark.parametrize("logits, targets", [
    (torch.empty(0, 3), torch.empty(0, dtype=torch.long)),
    (torch.ones(2, 3), torch.tensor([0, 3])),
    (torch.ones(2, 3), torch.tensor([0, -1])),
    (torch.ones(2, 3), torch.tensor([0.0, 1.0])),
    (torch.ones(2, 3), torch.tensor([[0], [1]])),
])
def test_cross_entropy_invalid_inputs(logits, targets):
    with pytest.raises((ValueError, TypeError)):
        CrossEntropyLoss()(logits, targets)
