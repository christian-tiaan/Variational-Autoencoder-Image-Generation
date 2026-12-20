"""Train and export a class-conditional Fashion-MNIST VAE experiment.

All outputs are experimental 28x28 grayscale images. This does not modify the
production model. The script saves class grids, reconstructions, interpolations,
latent traversals, metrics, and the best validation checkpoint.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.utils import save_image

from api.class_conditional_architecture import ClassConditionalVAE, FASHION_MNIST_CLASSES


def objective(reconstruction, target, mu, logvar, beta):
    bce = F.binary_cross_entropy(reconstruction, target, reduction="sum") / target.size(0)
    kl = -0.5 * torch.sum(1 + logvar - mu.square() - logvar.exp()) / target.size(0)
    return bce + beta * kl, bce.detach(), kl.detach()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--latent-dim", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=0.0007)
    p.add_argument("--beta", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="experiments/class_conditional")
    args = p.parse_args()
    if min(args.epochs, args.batch_size, args.latent_dim) < 1 or args.beta < 0:
        p.error("epochs, batch size, and latent dimension must be positive; beta cannot be negative")

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device("cpu")
    dataset = datasets.FashionMNIST("data", train=True, download=True, transform=transforms.ToTensor())
    train_set, val_set = random_split(
        dataset, [55000, 5000], generator=torch.Generator().manual_seed(args.seed)
    )
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = ClassConditionalVAE(latent_dim=args.latent_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    best, best_epoch, stale = float("inf"), 0, 0
    rows = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_sum = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            reconstruction, mu, logvar = model(images, labels)
            loss, _, _ = objective(reconstruction, images, mu, logvar, args.beta)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_sum += loss.item() * images.size(0)

        model.eval()
        val_sum = val_bce = val_kl = 0.0
        with torch.inference_mode():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                reconstruction, mu, logvar = model(images, labels, sample=False)
                loss, bce, kl = objective(reconstruction, images, mu, logvar, args.beta)
                n = images.size(0)
                val_sum += loss.item() * n
                val_bce += bce.item() * n
                val_kl += kl.item() * n
        metrics = {
            "epoch": epoch,
            "train_objective": train_sum / len(train_set),
            "validation_objective": val_sum / len(val_set),
            "validation_bce_per_image": val_bce / len(val_set),
            "validation_kl_per_image": val_kl / len(val_set),
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        rows.append(metrics)
        scheduler.step(metrics["validation_objective"])
        if metrics["validation_objective"] < best:
            best = metrics["validation_objective"]
            best_epoch, stale = epoch, 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "latent_dim": args.latent_dim,
                "num_classes": 10,
                "class_names": list(FASHION_MNIST_CLASSES),
                "beta": args.beta,
                "best_epoch": best_epoch,
                "best_validation_objective": best,
            }, out / "class_conditional_vae_best.pth")
        else:
            stale += 1
        print(f"epoch={epoch:02d} train={metrics['train_objective']:.4f} "
              f"val={metrics['validation_objective']:.4f} bce={metrics['validation_bce_per_image']:.4f}", flush=True)
        if stale >= 7:
            print(f"Early stopping; best epoch {best_epoch}", flush=True)
            break

    with (out / "training_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    checkpoint = torch.load(out / "class_conditional_vae_best.pth", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 8 independent samples for every class (80 generated images).
    with torch.inference_mode():
        labels = torch.arange(10).repeat_interleave(8)
        samples = model.generate(labels)
        save_image(samples, out / "generated_all_classes.png", nrow=8, padding=2)

        # Fixed validation examples and their deterministic reconstructions.
        clean, clean_labels = next(iter(val_loader))
        clean, clean_labels = clean[:32], clean_labels[:32]
        reconstructed, _, _ = model(clean, clean_labels, sample=False)
        save_image(torch.cat([clean, reconstructed]), out / "reconstruction_comparison.png", nrow=16, padding=2)

        # Per-class examples in a labelled row/column order: 8 samples per class.
        class_grid = samples.reshape(10, 8, 1, 28, 28).transpose(0, 1).reshape(80, 1, 28, 28)
        save_image(class_grid, out / "class_comparison_grid.png", nrow=10, padding=2)

        # Latent interpolation between two real examples of each selected class.
        interp_images, interp_labels = [], []
        for cls in range(10):
            candidates = torch.where(clean_labels == cls)[0]
            if candidates.numel() >= 2:
                a, b = clean[candidates[0]], clean[candidates[1]]
            else:
                a, b = clean[cls % len(clean)], clean[(cls + 1) % len(clean)]
            label = torch.tensor([cls] * 9)
            mu_a, _ = model.encode(a.unsqueeze(0), torch.tensor([cls]))
            mu_b, _ = model.encode(b.unsqueeze(0), torch.tensor([cls]))
            z = torch.stack([torch.lerp(mu_a[0], mu_b[0], t) for t in torch.linspace(0, 1, 9)])
            interp_images.append(model.decode(z, label))
            interp_labels.append(label)
        save_image(torch.cat(interp_images), out / "latent_interpolations.png", nrow=9, padding=2)

        # Latent traversal: vary the first latent coordinate for each class.
        traversal = []
        values = torch.linspace(-2.5, 2.5, 9)
        for cls in range(10):
            z = torch.zeros(9, args.latent_dim)
            z[:, 0] = values
            traversal.append(model.decode(z, torch.full((9,), cls, dtype=torch.long)))
        save_image(torch.cat(traversal), out / "latent_traversal.png", nrow=9, padding=2)

    print(f"BEST_EPOCH={best_epoch} BEST_VALIDATION_OBJECTIVE={best:.6f}", flush=True)
    print(f"Saved all image outputs to {out}", flush=True)


if __name__ == "__main__":
    main()
