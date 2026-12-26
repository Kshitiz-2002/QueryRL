# Status

## GPU plan (written before the main runs, from the smoke test)

One RTX 5060 laptop GPU. Limit: 20 GPU hours in total.

| Work | Estimate |
|---|---|
| Smoke tests and speed checks, already done | 0.5 h |
| SFT: 500 steps, 3 seeds, plus one other learning rate | 2.5 h |
| GRPO pilots to choose the learning rate: 3 rates, 2 starting points, 100 steps | 2 h |
| GRPO from base: 300 steps, 3 seeds | 3 h |
| GRPO after SFT: 300 steps, 3 seeds | 3 h |
| All evaluations | 0.5 h |
| **Total** | **11.5 h** |
