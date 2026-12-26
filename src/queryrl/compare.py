"""Final comparison from saved raw outputs: table, paired differences, failure sample.

    python -m queryrl.compare --split test
"""

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from .evaluate import RESULTS, load_scored, summarise
from .stats import paired_bootstrap

SYSTEMS = ["base", "few-shot", "sft", "grpo", "sft-grpo"]
PAIRS = [("sft", "few-shot"), ("sft-grpo", "sft"), ("grpo", "base")]


def runs_of(split):
    """{system: [run names]}; a run is <system> or <system>-s<seed>."""
    runs = defaultdict(list)
    for path in sorted((RESULTS / split).glob("*.jsonl")):
        system = re.sub(r"-s\d+$", "", path.stem)
        if system in SYSTEMS:
            runs[system].append(path.stem)
    return runs


def per_question(names, split, key):
    """Score per question, averaged over seeds."""
    seeds = [{r["id"]: r[key] for r in load_scored(n, split)} for n in names]
    return {i: float(np.mean([s[i] for s in seeds])) for i in seeds[0]}


def compare(split):
    runs = runs_of(split)
    report = {"systems": {}, "differences": {}}
    for system in SYSTEMS:
        if system in runs:
            report["systems"][system] = {
                name: summarise(load_scored(name, split)) for name in runs[system]}
    for key in ("match_both", "match"):
        for a, b in PAIRS:
            if a in runs and b in runs:
                x, y = per_question(runs[a], split, key), per_question(runs[b], split, key)
                assert x.keys() == y.keys(), "systems answered different questions"
                report["differences"][f"{a} vs {b} ({key})"] = paired_bootstrap(
                    list(x.values()), [y[i] for i in x])
    return report


def sample_failures(name, split, n=30, seed=0):
    wrong = [r for r in load_scored(name, split) if not r["match_both"]]
    return random.Random(seed).sample(wrong, min(n, len(wrong)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", default="test", choices=["val", "test"])
    split = p.parse_args().split
    report = compare(split)
    Path(RESULTS / f"comparison_{split}.json").write_text(json.dumps(report, indent=2) + "\n")
    print("| run | accuracy, both databases | accuracy, first database | valid SQL |")
    print("|---|---|---|---|")
    for runs in report["systems"].values():
        for name, s in runs.items():
            print(f"| {name} | {s['accuracy_both_databases']:.1%} | {s['accuracy']:.1%} "
                  f"| {s['valid_sql']:.1%} |")
    for name, d in report["differences"].items():
        print(f"{name}: {d['diff']:+.1%} [{d['low']:+.1%}, {d['high']:+.1%}]")


if __name__ == "__main__":
    main()
