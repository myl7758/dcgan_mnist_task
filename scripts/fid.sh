#!/usr/bin/env bash
set -euo pipefail

python -m dcgan_mnist.fid \
  --checkpoint outputs/dcgan_mnist/checkpoints/generator_final.pt \
  --num-samples 5000 \
  --batch-size 64 \
  --device auto
