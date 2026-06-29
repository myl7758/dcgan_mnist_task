#!/usr/bin/env bash
set -euo pipefail

python -m dcgan_mnist.train \
  --epochs 10 \
  --batch-size 128 \
  --fid-samples 5000 \
  --fid-batch-size 64 \
  --device auto
