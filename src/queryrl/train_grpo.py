"""GRPO with LoRA and the execution reward.

    python -m queryrl.train_grpo --config configs/grpo.json --out outputs/grpo-s0
    python -m queryrl.train_grpo ... --adapter outputs/sft-s0/adapter     # SFT, then GRPO
"""

import argparse
import json
from pathlib import Path

from datasets import Dataset
from transformers.trainer_utils import get_last_checkpoint
from trl import GRPOConfig, GRPOTrainer

from .data import load_split, read_jsonl, write_jsonl
from .model import add_lora, load_model, load_tokenizer, prompt_text
from .reward import score
from .train_common import Monitor, load_config, precision_flags, train_and_save


def make_reward(log_path):
    """A TRL reward function that also saves every completion with its reward parts."""

    def execution_reward(completions, context, sql, id, trainer_state=None, **_):
        step = trainer_state.global_step if trainer_state else 0
        all_parts = [score(c, x, s) for c, x, s in zip(completions, context, sql)]
        with open(log_path, "a", encoding="utf-8") as f:
            for text, parts, i in zip(completions, all_parts, id):
                f.write(json.dumps({"step": step, "id": i, "text": text, **parts}) + "\n")
        return [p["reward"] for p in all_parts]

    return execution_reward


def drop_unsaved_steps(path, checkpoint):
    """After a crash, forget completions newer than the checkpoint: those steps run again."""
    if path.exists():
        step = int(checkpoint.rsplit("-", 1)[1]) if checkpoint else 0
        write_jsonl(path, [r for r in read_jsonl(path) if r["step"] < step])


def run(config, out, rows):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    drop_unsaved_steps(out / "completions.jsonl", get_last_checkpoint(out))
    tokenizer = load_tokenizer(config["model"])
    dataset = Dataset.from_list([
        {
            "prompt": prompt_text(tokenizer, r["context"], r["question"]),
            "context": r["context"], "sql": r["sql"], "id": r["id"],
        }
        for r in rows
    ])
    adapter = config.get("adapter")
    model = load_model(config["model"], adapter, trainable=True)
    if not adapter:
        model = add_lora(model, config["lora_rank"])
    # In TRL the batch size counts completions, so questions per step = batch / num_generations.
    args = GRPOConfig(
        output_dir=str(out),
        num_generations=config["num_generations"],
        per_device_train_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["grad_accum"],
        max_completion_length=config["max_new_tokens"],
        temperature=config["temperature"],
        loss_type="grpo",  # this TRL version defaults to "dapo"
        scale_rewards="group",
        beta=config["beta"],
        epsilon=config["epsilon"],
        max_steps=config["max_steps"],
        learning_rate=config["lr"],
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=config["warmup_steps"],
        logging_steps=config["logging_steps"],
        save_steps=config["save_steps"],
        activation_checkpointing=True,  # long answers don't fit in 8 GB without it
        torch_empty_cache_steps=1,
        seed=config["seed"],
        report_to="none",
        **precision_flags(),
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=make_reward(out / "completions.jsonl"),
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=[Monitor()],
    )
    train_and_save(trainer, out, config)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/grpo.json")
    p.add_argument("--out", required=True)
    p.add_argument("--adapter", help="start from this LoRA adapter instead of the base model")
    p.add_argument("--limit", type=int, help="use only the first N questions")
    p.add_argument("--max-steps", type=int, dest="max_steps")
    p.add_argument("--lr", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--model")
    a = vars(p.parse_args())
    config, out, limit = a.pop("config"), a.pop("out"), a.pop("limit")
    run(load_config(config, **a), out, load_split("grpo")[:limit])


if __name__ == "__main__":
    main()
