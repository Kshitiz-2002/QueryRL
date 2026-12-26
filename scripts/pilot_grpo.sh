#!/usr/bin/env bash
# Choose the GRPO learning rate on validation, for each starting point.
# Usage: scripts/pilot_grpo.sh <SFT adapter folder>
set -e
for lr in 2e-5 5e-5 5e-6; do
  python -m queryrl.train_grpo --out outputs/pilot-grpo-lr$lr --lr $lr --max-steps 100
  python -m queryrl.evaluate --name pilot-grpo-lr$lr --adapter outputs/pilot-grpo-lr$lr/adapter
  python -m queryrl.train_grpo --out outputs/pilot-sft-grpo-lr$lr --lr $lr --max-steps 100 --adapter "$1"
  python -m queryrl.evaluate --name pilot-sft-grpo-lr$lr --adapter outputs/pilot-sft-grpo-lr$lr/adapter
done
