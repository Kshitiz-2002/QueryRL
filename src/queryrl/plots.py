r"""Plots for the README, drawn from saved files only.

    python -m queryrl.plots --sft outputs/sft-s0 --grpo outputs/grpo-s0 \
        --sft-grpo outputs/sft-grpo-s0
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .data import read_jsonl  # noqa: E402
from .evaluate import RESULTS  # noqa: E402

OUT = RESULTS / "plots"
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
NAMES = {"base": "Base", "few-shot": "Base, 3 examples", "sft": "SFT", "grpo": "GRPO from base",
         "sft-grpo": "SFT, then GRPO"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c9c9c9", "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                     "grid.color": "#ececec", "axes.axisbelow": True})


def read_log(run):
    with open(Path(run) / "log.csv", newline="") as f:
        return list(csv.DictReader(f))


def column(log, key):
    pairs = [(int(r["step"]), float(r[key])) for r in log if r.get(key)]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def smooth(values, window=15):
    """Running mean over the last `window` points."""
    return [float(np.mean(values[max(0, i - window + 1):i + 1])) for i in range(len(values))]


def reward_curves(runs):
    """runs: {label: run folder}. Shares per training step from the saved completions."""
    panels = {"match": "Result matches", "runs": "Valid SQL", "reward": "Mean reward",
              "cut": "Tokens per completion"}
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), constrained_layout=True)
    for (label, run), color in zip(runs.items(), (BLUE, ORANGE)):
        by_step = defaultdict(list)
        for r in read_jsonl(Path(run) / "completions.jsonl"):
            by_step[r["step"]].append(r)
        steps = sorted(by_step)
        for ax, key in zip(axes, panels):
            if key == "cut":
                x, y = column(read_log(run), "completions/mean_length")
            else:
                x, y = steps, [np.mean([r[key] for r in by_step[s]]) for s in steps]
            ax.plot(x, y, color=color, alpha=0.18, lw=1)
            ax.plot(x, smooth(y), color=color, lw=2, label=label)
    for ax, title in zip(axes, panels.values()):
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("GRPO step")
    axes[0].legend(frameon=False, loc="lower right")
    save(fig, "reward_curves")


def sft_loss(run):
    x, y = column(read_log(run), "loss")
    fig, ax = plt.subplots(figsize=(6, 3.2), constrained_layout=True)
    ax.plot(x, y, color=BLUE, lw=2)
    ax.set(xlabel="SFT step")
    ax.set_title("SFT training loss", loc="left", fontsize=11)
    save(fig, "sft_loss")


def accuracy_bars(split):
    """Accuracy per system (mean over seeds) with a bootstrap interval."""
    from .compare import per_question, runs_of

    runs = runs_of(split)
    systems = [s for s in NAMES if s in runs]
    fig, ax = plt.subplots(figsize=(7, 3.2), constrained_layout=True)
    rng = np.random.default_rng(0)
    for y, system in enumerate(reversed(systems)):
        scores = np.array(list(per_question(runs[system], split, "match_both").values()))
        means = scores[rng.integers(0, len(scores), (10_000, len(scores)))].mean(axis=1)
        low, high = np.percentile(means, [2.5, 97.5])
        mean = scores.mean()
        ax.barh(y, mean, color=BLUE, height=0.55)
        ax.plot([low, high], [y, y], color=INK, lw=1.2)
        ax.text(high + 0.01, y, f"{mean:.1%}", va="center")
    ax.set_yticks(range(len(systems)), [NAMES[s] for s in reversed(systems)], color=INK)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Accuracy on both databases, {split} set (line: 95% interval)",
                 loc="left", fontsize=11)
    save(fig, f"accuracy_{split}")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sft")
    p.add_argument("--grpo")
    p.add_argument("--sft-grpo", dest="sft_grpo")
    p.add_argument("--split", default="test")
    a = p.parse_args()
    if a.sft:
        sft_loss(a.sft)
    runs = {NAMES["grpo"]: a.grpo, NAMES["sft-grpo"]: a.sft_grpo}
    if any(runs.values()):
        reward_curves({k: v for k, v in runs.items() if v})
    accuracy_bars(a.split)
    print(json.dumps([str(f) for f in OUT.glob("*.png")]))


if __name__ == "__main__":
    main()
