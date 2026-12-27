# QueryRL

I took a small language model (Qwen3-0.6B) and trained it to turn questions into SQL, first with ordinary fine-tuning and then with reinforcement learning. The reward for the second part comes from running the SQL and comparing the result, so no AI judge is involved.

**The question: does reinforcement learning with an execution reward add anything on top of ordinary fine-tuning?**

**The answer here: no.** Adding GRPO after fine-tuning changed test accuracy by −0.3 points (95% interval −2.5 to +1.9). GRPO did help when it started from the untrained base model: +10.0 points (+6.7 to +13.3). That is still less than fine-tuning gave.

## Results

500 test questions, never used for training or for choosing a setting. A query counts as correct if it returns the right rows on the original database **and** on a second copy with changed data. Trained systems show the mean of 3 seeds, with the lowest and highest seed in brackets.

| System | Correct on both databases | Correct on the first database | Valid SQL | Tokens per answer |
|---|---|---|---|---|
| 1. Base model | 41.2% | 48.0% | 90.2% | 28 |
| 2. Base model, 3 examples in the prompt | 41.0% | 49.2% | 90.2% | 26 |
| 3. Fine-tuning (SFT) | **58.4%** (58.2–58.6) | 64.7% | 96.1% | 27 |
| 4. GRPO from the base model | 51.2% (50.4–51.6) | 59.0% | 95.5% | 94 |
| 5. SFT, then GRPO | 58.1% (55.8–59.4) | 65.1% | 97.0% | 27 |

"Correct on the first database" leaves out the check on the second one.

| Comparison | Difference, both databases | 95% interval |
|---|---|---|
| SFT vs 3 examples (3 vs 2) | +17.4 points | +13.5 to +21.3 |
| **SFT then GRPO vs SFT (5 vs 3)** | **−0.3 points** | **−2.5 to +1.9** |
| GRPO vs base (4 vs 1) | +10.0 points | +6.7 to +13.3 |

The intervals come from a paired bootstrap over questions, with each question averaged over the 3 seeds. They cover the choice of questions, not the luck of a training run. With 3 seeds, a small effect in either direction can't be ruled out.

![Test accuracy per system](results/plots/accuracy_test.png)

### By query type

Correct on both databases. The last four types have few questions, so read them with care.

| Type | Questions | Base | 3 examples | SFT | GRPO | SFT, then GRPO |
|---|---|---|---|---|---|---|
| Basic SQL | 241 | 63.1% | 62.7% | 75.2% | 68.6% | 75.2% |
| Aggregation | 136 | 27.9% | 28.7% | 50.7% | 41.2% | 50.2% |
| Single join | 73 | 13.7% | 15.1% | 42.9% | 37.9% | 44.7% |
| Subqueries | 22 | 22.7% | 13.6% | 25.8% | 18.2% | 22.7% |
| Window functions | 18 | 0.0% | 0.0% | 3.7% | 0.0% | 0.0% |
| Multiple joins | 6 | 16.7% | 16.7% | 61.1% | 50.0% | 50.0% |
| Set operations | 4 | 0.0% | 0.0% | 8.3% | 0.0% | 0.0% |

### Speed

On an RTX 5060 laptop GPU with 16 questions at a time, most systems take 0.13 to 0.22 seconds per question. GRPO from the base model takes 0.32 to 0.67 seconds because its answers are longer.

## Why did GRPO add nothing after fine-tuning?

GRPO learns by comparing 8 answers to the same question. If all 8 get the same reward, that question teaches nothing.

- **Few questions still taught anything.** In the last 100 steps after SFT, 52% of the questions had 8 correct answers and another 21% had 8 equally bad ones. Only 28% gave any learning signal.
- **The changes cancelled out.** Compared with SFT, GRPO fixed 89 answers and broke 94, summed over the 3 seeds. About half of the queries were identical to before.
- **The runs were short.** Each one saw 1,200 questions once. SFT saw 8,000 questions with a full answer to each. A longer run, harder questions or a stricter reward might give another result. I didn't test that.

These numbers fit the result, but I didn't run an experiment that proves the cause.

![GRPO training curves](results/plots/reward_curves.png)

The curves are for seed 0. Faint lines are single steps, strong lines a running mean of 15 steps. The two runs go up and down together because they see the same questions in the same order. The first three panels are measured on training questions, with sampling.

### One side effect

Starting from the base model, GRPO made the answers longer: from 28 tokens to 54, 126 and 100 in the three seeds. The model began to explain its query in words. The reward ignores length, so nothing discouraged this. The accuracy of the three seeds is about the same.

## What goes wrong

I looked at 30 failures of the SFT model ([docs/FAILURES.md](docs/FAILURES.md)):

| Bad data in the example | Wrong column | Wrong join | Wrong aggregation | Misread question |
|---|---|---|---|---|
| 14 | 6 | 4 | 3 | 3 |

The largest group isn't the model's fault. In 12 of the 30, its answer looked right or reasonable, and the reference query didn't match the question.

## How it works

1. **Data:** [`gretelai/synthetic_text_to_sql`](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) (Apache 2.0), filtered to questions whose correct query runs in SQLite and can't be answered by a trivial query. 8,000 questions for SFT, 2,000 for GRPO, 300 for validation, 500 for the test.
2. **Reward:** 1.0 if the rows match, 0.1 if the query runs but the rows are wrong, 0 for errors, forbidden statements and hard-coded answers. Every query runs read-only in a new in-memory database with time and row limits.
3. **Training:** LoRA with rank 16, using TRL's `SFTTrainer` and `GRPOTrainer`. SFT is one pass over 8,000 examples. GRPO is 300 steps of 4 questions with 8 answers each.
4. **Settings** were chosen on validation, then everything was committed before the one test run. The commit is in [results/test_commit.txt](results/test_commit.txt), and every raw answer is in `results/test/`.

`grpo_minimal.py` shows one GRPO step in plain PyTorch, without TRL.

## How to reproduce

Python 3.11 and an NVIDIA GPU with 8 GB. Everything except the main training also runs on a CPU. The scripts are for bash (Git Bash on Windows).

```bash
python -m venv .venv && source .venv/Scripts/activate      # Linux: .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[train,demo,dev]"
pytest -q                                                  # 73 tests, no GPU needed

python -m queryrl.data                                     # download, filter and split
python -m queryrl.evaluate --check                         # correct queries 100%, broken ones 0%
python -m queryrl.smoke --out outputs/smoke                # a short run of everything

bash scripts/pilot_sft.sh                                  # SFT learning rate; the winner is seed 0
cp -r outputs/sft-lr2e-4 outputs/sft-s0
bash scripts/sft_seeds.sh
bash scripts/pilot_grpo.sh outputs/sft-s0/adapter          # GRPO learning rate
bash scripts/main_grpo.sh                                  # 6 GRPO runs, can be resumed
bash scripts/final_test.sh                                 # needs a clean git tree
```

Results are never overwritten, so move `results/val` and `results/test` away before you repeat a run. The seed doesn't fix every random choice (the starting LoRA weights are drawn before it is set), so expect slightly different numbers.

**Demo:** base and trained model side by side, on a CPU.

```bash
QUERYRL_ADAPTER=outputs/sft-s0/adapter uvicorn queryrl.demo:app
```

## Limits

- **The filter leaves simpler queries.** Of 100,000 training examples, 46,012 are left: 10,243 were not read-only, 21,921 don't run in SQLite, 14,125 return nothing or only NULL, and 7,699 are matched by a trivial query. Of 5,851 test examples, 2,737 are left (613, 1,219, 835 and 447 removed by the same rules). Removing overlap with the training data leaves 1,684, and 500 of those are used.
- **The data is synthetic and noisy.** Many reference queries don't match their question. This lowers every score, and part of what SFT learns is the style of this dataset, such as which columns to return.
- **The tables are tiny.** Half have 3 rows or fewer, printed in the prompt. Real databases are nothing like that.
- **A wrong query can get the full reward by luck.** The second database catches some of these at test time, but it isn't used in the reward.
- **SFT and GRPO from base aren't a like-for-like comparison.** SFT got 8,000 questions with answers, GRPO 1,200 with only a score. SFT then GRPO also saw 1,200 more questions than SFT alone.
- **One small model, one dataset, 3 seeds**, and little tuning: 2 learning rates for SFT and 3 for GRPO. The best GRPO rate was the highest one tried.
- **Rows with ties:** if the reference has `ORDER BY`, the order must match exactly, so a correct query can lose on a tie.

More: [status](docs/STATUS.md), [decisions](docs/DECISIONS.md), [blocked work](docs/BLOCKED.md).
