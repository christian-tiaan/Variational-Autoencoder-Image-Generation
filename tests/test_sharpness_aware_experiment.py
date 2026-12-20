import torch

from sharpness_aware_experiment import gradient_map, sharpness_aware_loss


def test_gradient_map_preserves_expected_shapes():
    image = torch.rand(2, 1, 28, 28)
    dx, dy = gradient_map(image)
    assert dx.shape == (2, 1, 28, 27)
    assert dy.shape == (2, 1, 27, 28)


def test_sharpness_aware_loss_is_finite_and_differentiable():
    prediction = torch.sigmoid(torch.randn(3, 1, 28, 28, requires_grad=True))
    target = torch.rand(3, 1, 28, 28)
    mu = torch.randn(3, 16, requires_grad=True)
    logvar = torch.randn(3, 16, requires_grad=True).clamp(-2, 2)
    loss, parts = sharpness_aware_loss(
        prediction, target, mu, logvar,
        beta=0.1, edge_weight=0.25, l1_weight=0.5,
    )
    assert torch.isfinite(loss)
    assert set(parts) == {"bce", "l1", "edge", "kl"}
    loss.backward()
    assert mu.grad is not None


def test_matching_images_have_zero_edge_error():
    image = torch.rand(2, 1, 28, 28)
    loss, parts = sharpness_aware_loss(
        image, image, torch.zeros(2, 16), torch.zeros(2, 16),
        beta=0.0, edge_weight=1.0, l1_weight=1.0,
    )
    assert parts["edge"].item() == 0.0
    assert parts["l1"].item() == 0.0
    assert torch.isfinite(loss)
