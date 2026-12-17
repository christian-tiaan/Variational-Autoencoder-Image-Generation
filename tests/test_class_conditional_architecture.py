"""Shape and validation tests for the separate class-conditional VAE."""
import pytest
import torch

from api.class_conditional_architecture import ClassConditionalVAE, FASHION_MNIST_CLASSES


def test_class_conditional_forward_and_generation_shapes():
    model = ClassConditionalVAE(latent_dim=12)
    images = torch.rand(4, 1, 28, 28)
    labels = torch.tensor([0, 2, 5, 9])
    reconstruction, mu, logvar = model(images, labels, sample=False)
    generated = model.generate(labels)
    assert reconstruction.shape == images.shape
    assert generated.shape == images.shape
    assert mu.shape == logvar.shape == (4, 12)


def test_every_fashion_mnist_label_is_named():
    assert len(FASHION_MNIST_CLASSES) == 10
    assert FASHION_MNIST_CLASSES[0] == "T-shirt/top"
    assert FASHION_MNIST_CLASSES[9] == "Ankle boot"


def test_model_rejects_label_outside_dataset_classes():
    model = ClassConditionalVAE()
    with pytest.raises(ValueError, match="Class labels"):
        model.generate(torch.tensor([10]))


def test_model_rejects_label_batch_size_mismatch():
    model = ClassConditionalVAE()
    with pytest.raises(ValueError, match="Expected 2 class labels"):
        model(torch.rand(2, 1, 28, 28), torch.tensor([1]), sample=False)
