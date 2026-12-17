"""Train the isolated class-conditional Fashion-MNIST VAE on CPU."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from api.class_conditional_architecture import ClassConditionalVAE, FASHION_MNIST_CLASSES


def loss_function(reconstruction, target, mu, logvar, beta: float):
    reconstruction_loss = nn.functional.binary_cross_entropy(reconstruction, target, reduction="sum")
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return reconstruction_loss + beta * kl, reconstruction_loss.detach(), kl.detach()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--output-dir", default="outputs/class_conditional")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.beta < 0:
        parser.error("epochs and batch-size must be positive; beta cannot be negative")

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device("cpu")
    dataset = datasets.FashionMNIST(
        root="data", train=True, download=True, transform=transforms.ToTensor()
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(args.seed),
    )
    model = ClassConditionalVAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = reconstruction_total = kl_total = 0.0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            reconstruction, mu, logvar = model(images, labels)
            loss, rec, kl = loss_function(reconstruction, images, mu, logvar, args.beta)
            (loss / images.shape[0]).backward()
            optimizer.step()
            total += float(loss.detach())
            reconstruction_total += float(rec)
            kl_total += float(kl)
        count = len(dataset)
        row = {
            "epoch": epoch,
            "loss_per_image": total / count,
            "reconstruction_per_image": reconstruction_total / count,
            "kl_per_image": kl_total / count,
        }
        history.append(row)
        print(row, flush=True)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "class_conditional_vae.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "latent_dim": model.latent_dim,
            "num_classes": model.num_classes,
            "class_names": list(FASHION_MNIST_CLASSES),
            "dataset": "fashion",
            "beta": args.beta,
            "epochs": args.epochs,
            "seed": args.seed,
        },
        checkpoint,
    )
    torch.save(history, output / "training_history.pt")
    model.eval()
    with torch.inference_mode():
        labels = torch.arange(10, device=device).repeat_interleave(4)
        samples = model.generate(labels).cpu()
    from PIL import Image
    import numpy as np

    grid = Image.new("L", (10 * 56, 4 * 56), color=255)
    for i, tensor in enumerate(samples):
        tile = Image.fromarray((tensor[0].numpy().clip(0, 1) * 255).astype("uint8"))
        tile = tile.resize((56, 56))
        grid.paste(tile, ((i // 4) * 56, (i % 4) * 56))
    grid.save(output / "class_samples.png")
    print(f"Saved {checkpoint} ({checkpoint.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
