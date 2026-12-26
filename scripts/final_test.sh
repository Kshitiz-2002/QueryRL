#!/usr/bin/env bash
# The only script that touches the test set. Run once, after everything is frozen and committed.
set -e
test -z "$(git status --porcelain)" || { echo "commit everything first"; exit 1; }
git rev-parse HEAD > results/test_commit.txt
python -m queryrl.evaluate --check --split test
python -m queryrl.evaluate --split test --name base
python -m queryrl.evaluate --split test --name few-shot --few-shot
for run in sft grpo sft-grpo; do
  for seed in 0 1 2; do
    python -m queryrl.evaluate --split test --name $run-s$seed --adapter outputs/$run-s$seed/adapter
  done
done
python -m queryrl.compare --split test
