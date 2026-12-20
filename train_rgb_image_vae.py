"""Train RGBImageVAE on CIFAR-10 and export colorful sample/reconstruction grids."""
from __future__ import annotations
import argparse, csv, random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from PIL import Image, ImageDraw
from rgb_image_vae import RGBImageVAE


def save_grid(tensor, path: Path, columns: int = 8):
    values = (tensor.detach().cpu().clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).astype("uint8")
    tile = 32
    rows = (len(values) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * tile, rows * tile), "white")
    for i, array in enumerate(values):
        canvas.paste(Image.fromarray(array), ((i % columns) * tile, (i // columns) * tile))
    canvas.save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--latent-dim", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output-dir", default="experiments/rgb_vae")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    transform = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.ToTensor()])
    dataset = datasets.CIFAR10(args.data_dir, train=True, download=True, transform=transform)
    train_set, val_set = random_split(dataset, [45000, 5000], generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=2)
    model = RGBImageVAE(args.latent_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0007, weight_decay=1e-5)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    best = float("inf"); history = []
    for epoch in range(1, args.epochs + 1):
        beta = 0.0005 + (0.0045 * min(1.0, epoch / 12))
        model.train(); total = 0.0
        for images, _ in train_loader:
            images = images.to(device)
            optimizer.zero_grad(set_to_none=True)
            reconstruction, mu, logvar = model(images)
            recon = F.l1_loss(reconstruction, images)
            kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon + beta * kl
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            total += loss.item() * len(images)
        model.eval(); val_total = 0.0; first = None; first_recon = None
        with torch.inference_mode():
            for images, _ in val_loader:
                images = images.to(device)
                reconstruction, mu, logvar = model(images, noise_scale=0.0)
                recon = F.l1_loss(reconstruction, images)
                kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
                val_total += (recon + beta * kl).item() * len(images)
                if first is None:
                    first, first_recon = images[:16].cpu(), reconstruction[:16].cpu()
        train_loss = total / len(train_set); val_loss = val_total / len(val_set)
        history.append((epoch, beta, train_loss, val_loss))
        print(f"epoch {epoch}/{args.epochs} train={train_loss:.6f} val={val_loss:.6f}", flush=True)
        if val_loss < best:
            best = val_loss
            torch.save({"model_state_dict": model.state_dict(), "latent_dim": args.latent_dim,
                        "dataset": "cifar10", "channels": 3, "image_size": 32,
                        "best_validation_loss": best, "epoch": epoch}, out / "rgb_vae_best.pth")
            save_grid(first_recon, out / "reconstruction_preview.png", columns=4)
    with (out / "training_metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f); writer.writerow(["epoch","beta","train_loss","validation_loss"]); writer.writerows(history)
    payload = torch.load(out / "rgb_vae_best.pth", map_location=device, weights_only=True)
    model.load_state_dict(payload["model_state_dict"]); model.eval()
    with torch.inference_mode():
        generated = model.generate(64)
        batch = next(iter(val_loader))[0][:16].to(device)
        variations = model.variations(batch[:1], count=8, strength=0.45)
        recon = model(batch, noise_scale=0.0)[0]
    save_grid(generated, out / "generated_rgb_samples.png")
    save_grid(torch.cat([batch.cpu(), recon.cpu()], dim=0), out / "input_and_reconstruction.png", columns=8)
    save_grid(variations, out / "uploaded_image_variations_demo.png", columns=4)
    print(f"best_validation_loss={best:.6f}; outputs={out.resolve()}", flush=True)

if __name__ == "__main__":
    main()
