#!/usr/bin/env bash
set -euo pipefail

python -m dcgan_mnist.generate \
  --checkpoint outputs/dcgan_mnist/checkpoints/generator_final.pt \
  --output outputs/dcgan_mnist/generated_grid.png \
  --num-images 64 \
  --device auto
