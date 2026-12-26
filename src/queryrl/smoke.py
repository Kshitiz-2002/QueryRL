"""Smoke test: 20 examples, 5 training steps, save, reload, evaluate. For SFT, GRPO and SFT+GRPO.

    python -m queryrl.smoke --out outputs/smoke                      # the real model
    python -m queryrl.smoke --out outputs/tiny --model trl-internal-testing/tiny-Qwen3ForCausalLM

The scores mean nothing. The times are used to estimate GPU hours.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from . import train_grpo, train_sft
from .data import load_split
from .evaluate import score_output, summarise
from .model import generate, load_model, load_tokenizer, prompt_text
from .train_common import load_config


def evaluate(model_name, adapter, rows):
    tokenizer = load_tokenizer(model_name)
    model = load_model(model_name, adapter)
    prompts = [prompt_text(tokenizer, r["context"], r["question"]) for r in rows]
    outputs, seconds = generate(model, tokenizer, prompts)
    return summarise([score_output(r, o) for r, o in zip(rows, outputs)], seconds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--model")
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--batch-size", type=int, dest="batch_size")
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; choose another --out")
    changes = {"model": a.model, "max_steps": a.steps, "save_steps": 2, "logging_steps": 1,
               "warmup_steps": 1, "batch_size": a.batch_size}
    sft = load_config("configs/sft.json", **changes)
    grpo = load_config("configs/grpo.json", **changes)
    val = load_split("val")[:20]
    report = {"label": "SMOKE TEST, not a result", "model": sft["model"],
              "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}

    def timed(name, work):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = work()
        report[name] = {"seconds": round(time.perf_counter() - start, 1)}
        if torch.cuda.is_available():
            report[name]["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        if result:
            report[name].update({k: v for k, v in result.items() if k != "by_type"})
        print(name, report[name], flush=True)

    timed("base_eval", lambda: evaluate(sft["model"], None, val))
    timed("sft", lambda: train_sft.run(sft, out / "sft", load_split("sft")[:20]))
    timed("sft_eval", lambda: evaluate(sft["model"], out / "sft/adapter", val))
    timed("grpo", lambda: train_grpo.run(grpo, out / "grpo", load_split("grpo")[:20]))
    timed("sft_grpo", lambda: train_grpo.run({**grpo, "adapter": str(out / "sft/adapter")},
                                             out / "sft_grpo", load_split("grpo")[:20]))
    timed("sft_grpo_eval", lambda: evaluate(sft["model"], out / "sft_grpo/adapter", val))
    (out / "smoke.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
