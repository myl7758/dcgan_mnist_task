"""FID evaluation for a trained MNIST DCGAN generator.

The generated and real MNIST images are converted from 1-channel 28x28 to 3-channel
299x299 uint8 tensors, which is the expected format for Inception-based FID.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from .models import Generator
from .utils import ensure_dir, get_device, images_to_uint8_3ch_299, save_json, set_seed


@torch.no_grad()
def compute_fid(
    checkpoint: str,
    data_dir: str = "data",
    out_dir: str = "outputs/dcgan_mnist",
    num_samples: int = 5000,
    batch_size: int = 64,
    latent_dim: int = 100,
    g_features: int = 64,
    device: str = "auto",
    num_workers: int = 2,
    seed: int = 42,
    feature_dim: int = 2048,
) -> float:
    """Compute FID between MNIST test images and generated images.

    Uses torchmetrics.image.fid.FrechetInceptionDistance. The first run may download
    Inception weights through torch-fidelity.
    """
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
    except Exception as exc:  # pragma: no cover - user environment dependent
        raise RuntimeError(
            "FID requires torchmetrics and torch-fidelity. Install with: "
            "pip install 'torchmetrics[image]' torch-fidelity"
        ) from exc

    if num_samples <= 0:
        raise ValueError("num_samples must be positive for FID computation.")

    set_seed(seed)
    device_obj = get_device(device)
    out_path = ensure_dir(out_dir)

    transform = transforms.ToTensor()
    real_dataset = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)
    real_loader = DataLoader(
        real_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    generator = Generator(latent_dim=latent_dim, feature_maps=g_features).to(device_obj)
    state = torch.load(checkpoint, map_location=device_obj)
    generator.load_state_dict(state)
    generator.eval()

    fid_metric = FrechetInceptionDistance(feature=feature_dim, normalize=False).to(device_obj)

    # Real images.
    seen_real = 0
    for real_images, _ in tqdm(real_loader, desc="FID real", leave=False):
        needed = min(batch_size, num_samples - seen_real)
        if needed <= 0:
            break
        real_images = real_images[:needed].to(device_obj, non_blocking=True)
        fid_metric.update(images_to_uint8_3ch_299(real_images, from_tanh=False), real=True)
        seen_real += needed

    # Generated images.
    seen_fake = 0
    while seen_fake < num_samples:
        current = min(batch_size, num_samples - seen_fake)
        noise = torch.randn(current, latent_dim, 1, 1, device=device_obj)
        fake_images = generator(noise)
        fid_metric.update(images_to_uint8_3ch_299(fake_images, from_tanh=True), real=False)
        seen_fake += current

    fid_value = float(fid_metric.compute().item())
    save_json(
        {
            "fid": fid_value,
            "num_samples": num_samples,
            "checkpoint": str(checkpoint),
            "feature_dim": feature_dim,
        },
        out_path / "fid_result.json",
    )
    return fid_value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute FID for a trained MNIST DCGAN generator.")
    parser.add_argument("--checkpoint", type=str, default="outputs/dcgan_mnist/checkpoints/generator_final.pt")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="outputs/dcgan_mnist")
    parser.add_argument("--num-samples", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=100)
    parser.add_argument("--g-features", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--feature-dim", type=int, default=2048)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fid_value = compute_fid(**vars(args))
    print(f"FID({args.num_samples} samples) = {fid_value:.4f}")


if __name__ == "__main__":
    main()
