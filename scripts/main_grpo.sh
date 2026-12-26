#!/usr/bin/env bash
# Main GRPO runs: 3 seeds from the base model and 3 after SFT.
# Safe to rerun: training resumes from its last checkpoint, finished evaluations are skipped.
set -e
for seed in 0 1 2; do
  for run in sft-grpo grpo; do
    name=$run-s$seed
    test -e results/val/$name.summary.json && continue
    start=(); if [ $run = sft-grpo ]; then start=(--adapter outputs/sft-s$seed/adapter); fi
    python -m queryrl.train_grpo --out outputs/$name --seed $seed "${start[@]}"
    python -m queryrl.evaluate --name $name --adapter outputs/$name/adapter
  done
done
