"""DCGAN model definitions for MNIST.

Generator input:  N x latent_dim x 1 x 1
Generator output: N x 1 x 28 x 28 in [-1, 1]
"""

from __future__ import annotations

import torch
from torch import nn


class Generator(nn.Module):
    """Small DCGAN generator for 28x28 grayscale MNIST images."""

    def __init__(self, latent_dim: int = 100, feature_maps: int = 64, channels: int = 1) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.net = nn.Sequential(
            # latent_dim x 1 x 1 -> (feature_maps*2) x 7 x 7
            nn.ConvTranspose2d(latent_dim, feature_maps * 2, kernel_size=7, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(feature_maps * 2),
            nn.ReLU(True),
            # -> feature_maps x 14 x 14
            nn.ConvTranspose2d(feature_maps * 2, feature_maps, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feature_maps),
            nn.ReLU(True),
            # -> channels x 28 x 28
            nn.ConvTranspose2d(feature_maps, channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class Discriminator(nn.Module):
    """Small DCGAN discriminator for 28x28 grayscale MNIST images."""

    def __init__(self, feature_maps: int = 64, channels: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # channels x 28 x 28 -> feature_maps x 14 x 14
            nn.Conv2d(channels, feature_maps, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # -> (feature_maps*2) x 7 x 7
            nn.Conv2d(feature_maps, feature_maps * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feature_maps * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # -> 1 x 1 x 1
            nn.Conv2d(feature_maps * 2, 1, kernel_size=7, stride=1, padding=0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1, 1).squeeze(1)


def weights_init(module: nn.Module) -> None:
    """DCGAN weight initialization: Conv ~ N(0, 0.02), BN weight ~ N(1, 0.02)."""
    classname = module.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(module.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(module.weight.data, 1.0, 0.02)
        nn.init.constant_(module.bias.data, 0.0)
