"""Train DCGAN on MNIST and optionally compute FID after training.

Example:
    python -m dcgan_mnist.train --epochs 10 --batch-size 128 --fid-samples 5000
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from .fid import compute_fid
from .models import Discriminator, Generator, weights_init
from .utils import ensure_dir, get_device, save_json, save_sample_grid, set_seed


def build_dataloader(data_dir: str, batch_size: int, num_workers: int) -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )
    dataset = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )


def train(args: argparse.Namespace) -> dict[str, float | str | int]:
    set_seed(args.seed)
    device = get_device(args.device)
    out_dir = ensure_dir(args.out_dir)
    ckpt_dir = ensure_dir(out_dir / "checkpoints")
    sample_dir = ensure_dir(out_dir / "samples")

    loader = build_dataloader(args.data_dir, args.batch_size, args.num_workers)

    generator = Generator(latent_dim=args.latent_dim, feature_maps=args.g_features).to(device)
    discriminator = Discriminator(feature_maps=args.d_features).to(device)
    generator.apply(weights_init)
    discriminator.apply(weights_init)

    criterion = nn.BCELoss()
    opt_g = optim.Adam(generator.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    opt_d = optim.Adam(discriminator.parameters(), lr=args.lr, betas=(args.beta1, 0.999))

    fixed_noise = torch.randn(args.sample_count, args.latent_dim, 1, 1, device=device)
    real_label = 1.0
    fake_label = 0.0

    history: list[dict[str, float | int]] = []
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        generator.train()
        discriminator.train()
        running_d = 0.0
        running_g = 0.0

        progress = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for real_images, _ in progress:
            real_images = real_images.to(device, non_blocking=True)
            batch_size = real_images.size(0)

            # 1) Update Discriminator: maximize log(D(x)) + log(1 - D(G(z))).
            discriminator.zero_grad(set_to_none=True)
            labels_real = torch.full((batch_size,), real_label, dtype=torch.float, device=device)
            out_real = discriminator(real_images)
            loss_d_real = criterion(out_real, labels_real)
            loss_d_real.backward()

            noise = torch.randn(batch_size, args.latent_dim, 1, 1, device=device)
            fake_images = generator(noise)
            labels_fake = torch.full((batch_size,), fake_label, dtype=torch.float, device=device)
            out_fake = discriminator(fake_images.detach())
            loss_d_fake = criterion(out_fake, labels_fake)
            loss_d_fake.backward()
            loss_d = loss_d_real + loss_d_fake
            opt_d.step()

            # 2) Update Generator: maximize log(D(G(z))).
            generator.zero_grad(set_to_none=True)
            labels_gen = torch.full((batch_size,), real_label, dtype=torch.float, device=device)
            out_gen = discriminator(fake_images)
            loss_g = criterion(out_gen, labels_gen)
            loss_g.backward()
            opt_g.step()

            running_d += loss_d.item()
            running_g += loss_g.item()
            progress.set_postfix(loss_d=f"{loss_d.item():.4f}", loss_g=f"{loss_g.item():.4f}")

        avg_d = running_d / len(loader)
        avg_g = running_g / len(loader)
        history.append({"epoch": epoch, "loss_d": avg_d, "loss_g": avg_g})

        save_sample_grid(generator, fixed_noise, sample_dir / f"epoch_{epoch:03d}.png")
        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save(generator.state_dict(), ckpt_dir / f"generator_epoch_{epoch:03d}.pt")
            torch.save(discriminator.state_dict(), ckpt_dir / f"discriminator_epoch_{epoch:03d}.pt")

        print(f"Epoch {epoch:03d}: loss_d={avg_d:.4f}, loss_g={avg_g:.4f}")

    final_g = ckpt_dir / "generator_final.pt"
    final_d = ckpt_dir / "discriminator_final.pt"
    torch.save(generator.state_dict(), final_g)
    torch.save(discriminator.state_dict(), final_d)

    result: dict[str, float | str | int] = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "latent_dim": args.latent_dim,
        "device": str(device),
        "train_seconds": round(time.time() - start, 2),
        "generator_checkpoint": str(final_g),
        "discriminator_checkpoint": str(final_d),
    }

    save_json({"args": vars(args), "history": history, "result": result}, out_dir / "training_log.json")

    if args.fid_samples > 0:
        fid_value = compute_fid(
            checkpoint=str(final_g),
            data_dir=args.data_dir,
            out_dir=str(out_dir),
            num_samples=args.fid_samples,
            batch_size=args.fid_batch_size,
            latent_dim=args.latent_dim,
            g_features=args.g_features,
            device=str(device),
            num_workers=args.num_workers,
            seed=args.seed,
            feature_dim=args.fid_feature_dim,
        )
        result["fid"] = float(fid_value)
        save_json(result, out_dir / "metrics.json")
        print(f"FID({args.fid_samples} samples) = {fid_value:.4f}")
    else:
        save_json(result, out_dir / "metrics.json")

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DCGAN on MNIST and compute FID.")
    parser.add_argument("--data-dir", type=str, default="data", help="MNIST download/cache directory.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/dcgan_mnist"), help="Output directory.")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs. 10-20 is reasonable for a quick assignment run.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=100)
    parser.add_argument("--g-features", type=int, default=64, help="Generator base feature maps.")
    parser.add_argument("--d-features", type=int, default=64, help="Discriminator base feature maps.")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--sample-count", type=int, default=64)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--fid-samples", type=int, default=5000, help="Set 0 to skip FID after training.")
    parser.add_argument("--fid-batch-size", type=int, default=64)
    parser.add_argument("--fid-feature-dim", type=int, default=2048, help="Inception feature dim. 2048 is standard FID.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
