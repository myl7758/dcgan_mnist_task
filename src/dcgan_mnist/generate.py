"""Generate sample MNIST-like images from a trained DCGAN generator."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .models import Generator
from .utils import ensure_dir, get_device, save_sample_grid, set_seed


@torch.no_grad()
def generate_samples(
    checkpoint: str,
    output: str = "outputs/dcgan_mnist/generated_grid.png",
    num_images: int = 64,
    nrow: int = 8,
    latent_dim: int = 100,
    g_features: int = 64,
    device: str = "auto",
    seed: int = 42,
) -> str:
    set_seed(seed)
    device_obj = get_device(device)
    generator = Generator(latent_dim=latent_dim, feature_maps=g_features).to(device_obj)
    generator.load_state_dict(torch.load(checkpoint, map_location=device_obj))
    generator.eval()

    output_path = Path(output)
    ensure_dir(output_path.parent)
    noise = torch.randn(num_images, latent_dim, 1, 1, device=device_obj)
    save_sample_grid(generator, noise, output_path, nrow=nrow)
    return str(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate sample grid from a trained DCGAN generator.")
    parser.add_argument("--checkpoint", type=str, default="outputs/dcgan_mnist/checkpoints/generator_final.pt")
    parser.add_argument("--output", type=str, default="outputs/dcgan_mnist/generated_grid.png")
    parser.add_argument("--num-images", type=int, default=64)
    parser.add_argument("--nrow", type=int, default=8)
    parser.add_argument("--latent-dim", type=int, default=100)
    parser.add_argument("--g-features", type=int, default=64)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = generate_samples(**vars(args))
    print(f"Generated image grid saved to: {path}")


if __name__ == "__main__":
    main()
