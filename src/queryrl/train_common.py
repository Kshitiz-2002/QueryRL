"""Pieces shared by the SFT and GRPO scripts."""

import csv
import json
from pathlib import Path

import torch
from transformers import TrainerCallback
from transformers.trainer_utils import get_last_checkpoint

from .model import pick_dtype

GPU_SHARE = 0.9  # of the GPU memory. 0.78 was too tight for a run with long answers


def load_config(path, **overrides):
    config = json.loads(Path(path).read_text())
    config.update({k: v for k, v in overrides.items() if v is not None})
    return config


def precision_flags():
    dtype = pick_dtype()
    return {"bf16": dtype == torch.bfloat16, "fp16": dtype == torch.float16,
            "use_cpu": not torch.cuda.is_available()}


class Monitor(TrainerCallback):
    """Adds GPU memory to the logs and stops at once if the loss is NaN."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        if torch.cuda.is_available():
            logs["gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
            state.log_history[-1]["gpu_mem_gb"] = logs["gpu_mem_gb"]
        if logs.get("loss") != logs.get("loss"):
            raise RuntimeError(f"loss is NaN at step {state.global_step}")


def train_and_save(trainer, out, config):
    """Train (resuming if there is a checkpoint), then save the adapter and a CSV of the log."""
    out = Path(out)
    if torch.cuda.is_available():
        # PyTorch keeps freed memory. Past the GPU's size, Windows moves it to slow system RAM.
        # With a cap, PyTorch reuses what it has instead. Training itself peaks at about 6 GB.
        torch.cuda.set_per_process_memory_fraction(GPU_SHARE)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    trainer.train(resume_from_checkpoint=get_last_checkpoint(out))
    trainer.save_model(str(out / "adapter"))
    write_log(trainer.state.log_history, out / "log.csv")


def write_log(history, path):
    keys = sorted({k for row in history for k in row}, key=lambda k: (k != "step", k))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(history)
