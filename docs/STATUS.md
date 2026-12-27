# Status

All five systems are trained and tested, with 3 seeds each for the trained ones. The results are in the [README](../README.md).

## What works

- Data loading, filters, splits and the second database
- Safe SQL execution, result comparison and the reward, with tests for tricks
- SFT and GRPO training, resumable after a crash or a pause
- Evaluation, bootstrap intervals and plots
- `grpo_minimal.py`, tested against numbers worked out by hand
- The demo, on a CPU. Checked in a browser with the SFT adapter: about 3 seconds per question after loading

## What doesn't, or wasn't checked

- **Kaggle:** the launcher in `kaggle/` has never been run, because no Kaggle login is set up. See [BLOCKED.md](BLOCKED.md).
- **CI:** the GitHub Actions file exists, but I haven't seen whether it passes. The tests pass on the laptop.
- **One known gap in the reward:** `SELECT 42 FROM t WHERE id = id` counts as reading the table. A search of all 57,600 answers from the main GRPO runs found no correct answer that used a constant like this.

## Checks before training (phase 3)

Same outcome on validation (300) and test (500). No model involved.

| Input | Correct | Valid SQL |
|---|---|---|
| The correct query, also inside a code block | 100% | 100% |
| Another question's query, a syntax error, nothing, or `SELECT 1` | 0% | 0% |
| `SELECT *` | 0% | 100% |

## Smoke tests

These are **not results**. A 5-step run of SFT, GRPO, and SFT then GRPO, with save, reload and evaluate, passed with a tiny model on the CPU and with Qwen3-0.6B on the GPU. Output: `results/smoke/`.

## GPU hours

One RTX 5060 laptop GPU with 8 GB. The limit was 20 hours. **About 15 were used.**

| Work | Planned | Used |
|---|---|---|
| Smoke tests and speed checks | 0.5 h | 0.5 h |
| SFT: 3 seeds, plus one other learning rate | 2.5 h | 1.0 h |
| GRPO pilots: 3 rates, 2 starting points | 2 h | 2.7 h |
| GRPO from base: 3 seeds | 3 h | 5.9 h |
| GRPO after SFT: 3 seeds | 3 h | 2.5 h |
| Evaluations, model loading, and steps repeated after stops | 0.5 h | about 2 h |
| **Total** | **11.5 h** | **about 15 h** |

The training rows come from the logs. The last row is an estimate from the clock.

## What happened during the runs

- Windows crashed once (hypervisor error 0x20001) during the first main run. Training continued from its last checkpoint. The cause is unknown.
- GPU memory spilled into system RAM and slowed some steps to 12 minutes. A memory cap fixed most of it, then stopped a run with long answers. Activation checkpointing solved that. These changes came between and during runs. They affect speed and rounding, not the method.
- I looked for reward tricks in the outputs of all six main runs and found none. The reward gave 0 to 10 answers that read no table column.

## Test output

`pytest`, run in two parts on 2026-12-27, on the CPU:

```
============================= 5 passed in 19.65s ==============================
....................................................................     [100%]
68 passed in 7.12s
```

The final test, `scripts/final_test.sh`, at commit `eea8783`:

```
| run | accuracy, both databases | accuracy, first database | valid SQL |
|---|---|---|---|
| base | 41.2% | 48.0% | 90.2% |
| few-shot | 41.0% | 49.2% | 90.2% |
| sft-s0 | 58.2% | 63.6% | 96.2% |
| sft-s1 | 58.6% | 65.4% | 96.0% |
| sft-s2 | 58.4% | 65.2% | 96.0% |
| grpo-s0 | 50.4% | 59.2% | 96.2% |
| grpo-s1 | 51.6% | 58.4% | 94.4% |
| grpo-s2 | 51.6% | 59.4% | 95.8% |
| sft-grpo-s0 | 59.4% | 66.4% | 95.6% |
| sft-grpo-s1 | 59.0% | 66.4% | 98.0% |
| sft-grpo-s2 | 55.8% | 62.4% | 97.4% |
sft vs few-shot (match_both): +17.4% [+13.5%, +21.3%]
sft-grpo vs sft (match_both): -0.3% [-2.5%, +1.9%]
grpo vs base (match_both): +10.0% [+6.7%, +13.3%]
sft vs few-shot (match): +15.5% [+11.7%, +19.3%]
sft-grpo vs sft (match): +0.3% [-1.9%, +2.6%]
grpo vs base (match): +11.0% [+7.9%, +14.2%]
```
