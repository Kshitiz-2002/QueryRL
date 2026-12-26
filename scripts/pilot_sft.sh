#!/usr/bin/env bash
# Choose the SFT learning rate on validation. The winner is also the seed 0 run.
set -e
for lr in 2e-4 5e-5; do
  python -m queryrl.train_sft --out outputs/sft-lr$lr --lr $lr --seed 0
  python -m queryrl.evaluate --name sft-lr$lr --adapter outputs/sft-lr$lr/adapter --split val
done
