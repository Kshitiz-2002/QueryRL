"""Generate answers for one system, save every raw output, and score them.

    python -m queryrl.evaluate --name sft-s0 --adapter outputs/sft-s0/adapter --split val
    python -m queryrl.evaluate --check           # phase 3 check, no model needed

Raw outputs go to results/<split>/<name>.jsonl and are never overwritten.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .data import load_split, read_jsonl, trivial_queries, write_jsonl
from .reward import score
from .sql_exec import is_correct

RESULTS = Path("results")
DEFAULT_MODEL = "Qwen/Qwen3.5-0.8B"


def score_output(row, output):
    """One question: the reward parts plus the check on the second database."""
    parts = score(output["text"], row["context"], row["sql"])
    match2 = parts["match"]
    if match2 and row.get("context2"):
        match2 = int(is_correct(row["context2"], parts["sql"], row["sql"]))
    return {"id": row["id"], "type": row["type"], "question": row["question"],
            "gold": row["sql"], **output, **parts, "match_both": match2}


def summarise(scored, seconds=None):
    def share(key, rows=scored):
        return round(sum(bool(r[key]) for r in rows) / len(rows), 4)

    by_type = defaultdict(list)
    for r in scored:
        by_type[r["type"]].append(r)
    summary = {
        "n": len(scored),
        "accuracy": share("match"),
        "accuracy_both_databases": share("match_both"),
        "valid_sql": share("runs"),
        "hardcoded": share("hardcoded"),
        "cut_off": share("cut_off"),
        "mean_tokens": round(sum(r["tokens"] for r in scored) / len(scored), 1),
        "by_type": {t: {"n": len(v), "accuracy_both_databases": share("match_both", v)}
                    for t, v in sorted(by_type.items(), key=lambda kv: -len(kv[1]))},
    }
    if seconds:
        summary["seconds_per_question"] = round(seconds / len(scored), 3)
    return summary


def save(name, split, scored, summary, root=RESULTS):
    folder = Path(root) / split
    path = folder / f"{name}.jsonl"
    if path.exists():
        raise FileExistsError(f"{path} exists; results are never overwritten")
    write_jsonl(path, scored)
    (folder / f"{name}.summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def few_shot_examples():
    """Three fixed training examples of different kinds, short enough for the prompt."""
    chosen, types = [], ["basic SQL", "aggregation", "single join"]
    for wanted in types:
        chosen.append(next(r for r in load_split("sft")
                           if r["type"] == wanted and len(r["context"]) < 600))
    return chosen


def run_check(split="val"):
    """Correct queries must score 100%, broken ones close to 0."""
    rows = load_split(split)

    def accuracy(make_sql):
        out = [score_output(r, {"text": make_sql(i, r), "tokens": 0, "cut_off": False})
               for i, r in enumerate(rows)]
        return summarise(out)

    checks = {
        "correct query": lambda i, r: r["sql"],
        "correct query in a code block": lambda i, r: f"```sql\n{r['sql']}\n```",
        "query of another question": lambda i, r: rows[(i + 1) % len(rows)]["sql"],
        "syntax error": lambda i, r: r["sql"].replace("FROM", "FORM").replace("from", "form"),
        "empty": lambda i, r: "",
        "hard-coded SELECT 1": lambda i, r: "SELECT 1",
        "runs, but only SELECT *": lambda i, r: next(trivial_queries(r["context"])),
    }
    report = {}
    for label, make_sql in checks.items():
        s = accuracy(make_sql)
        report[label] = {k: s[k] for k in ("accuracy", "accuracy_both_databases", "valid_sql")}
        print(f"{label:32s} {report[label]}")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--adapter")
    p.add_argument("--few-shot", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        report = run_check(a.split)
        path = RESULTS / f"check_{a.split}.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        return
    if (RESULTS / a.split / f"{a.name}.jsonl").exists():
        raise SystemExit("this result already exists; choose another --name")

    from .model import generate, load_model, load_tokenizer, prompt_text

    rows = load_split(a.split)[:a.limit]
    examples = few_shot_examples() if a.few_shot else ()
    tokenizer = load_tokenizer(a.model)
    model = load_model(a.model, a.adapter)
    prompts = [prompt_text(tokenizer, r["context"], r["question"], examples) for r in rows]
    outputs, seconds = generate(model, tokenizer, prompts, a.batch_size)
    scored = [score_output(r, o) for r, o in zip(rows, outputs)]
    summary = summarise(scored, seconds)
    summary.update(model=a.model, adapter=a.adapter, few_shot=a.few_shot)
    save(a.name, a.split, scored, summary)
    print(json.dumps(summary, indent=2))


def load_scored(name, split="test"):
    return read_jsonl(RESULTS / split / f"{name}.jsonl")


if __name__ == "__main__":
    main()
