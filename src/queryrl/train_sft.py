"""Supervised fine-tuning with LoRA.

    python -m queryrl.train_sft --config configs/sft.json --out outputs/sft-s0
"""

import argparse
from pathlib import Path

from datasets import Dataset
from trl import SFTConfig, SFTTrainer

from .data import load_split
from .model import add_lora, load_model, load_tokenizer, prompt_text
from .train_common import Monitor, load_config, precision_flags, train_and_save


def run(config, out, rows):
    Path(out).mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(config["model"])
    dataset = Dataset.from_list([
        {
            "prompt": prompt_text(tokenizer, r["context"], r["question"]),
            "completion": r["sql"].strip() + tokenizer.eos_token,
        }
        for r in rows
    ])
    args = SFTConfig(
        output_dir=str(out),
        max_length=config["max_length"],
        per_device_train_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["grad_accum"],
        num_train_epochs=config["epochs"],
        max_steps=config.get("max_steps", -1),
        learning_rate=config["lr"],
        lr_scheduler_type="cosine",
        warmup_steps=config["warmup_steps"],
        logging_steps=config["logging_steps"],
        save_steps=config["save_steps"],
        save_total_limit=2,
        gradient_checkpointing=config["gradient_checkpointing"],
        seed=config["seed"],
        report_to="none",
        **precision_flags(),
    )
    trainer = SFTTrainer(
        model=add_lora(load_model(config["model"]), config["lora_rank"]),
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=[Monitor()],
    )
    train_and_save(trainer, out, config)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/sft.json")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, help="use only the first N examples")
    p.add_argument("--max-steps", type=int, dest="max_steps")
    p.add_argument("--lr", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--model")
    a = vars(p.parse_args())
    config, out, limit = a.pop("config"), a.pop("out"), a.pop("limit")
    run(load_config(config, **a), out, load_split("sft")[:limit])


if __name__ == "__main__":
    main()
