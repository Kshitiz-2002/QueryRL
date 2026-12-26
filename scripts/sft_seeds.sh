#!/usr/bin/env bash
# SFT with the chosen settings (configs/sft.json) and two more seeds.
set -e
for seed in 1 2; do
  python -m queryrl.train_sft --out outputs/sft-s$seed --seed $seed
  python -m queryrl.evaluate --name sft-s$seed --adapter outputs/sft-s$seed/adapter
done
