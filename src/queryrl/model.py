"""Load the model, add LoRA, and generate answers in batches."""

import time

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .prompts import messages


def pick_dtype():
    """bf16 where the GPU supports it natively, fp16 on a T4, fp32 on a CPU."""
    if not torch.cuda.is_available():
        return torch.float32
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float16


def load_tokenizer(name):
    tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(name, adapter=None, trainable=False):
    """The base model, with a saved LoRA adapter on top if one is given."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(name, dtype=pick_dtype()).to(device)
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=trainable)
    return model


def add_lora(model, rank=16):
    config = LoraConfig(
        r=rank, lora_alpha=2 * rank, target_modules="all-linear", task_type="CAUSAL_LM"
    )
    return get_peft_model(model, config)  # keeps the LoRA weights in fp32


def prompt_text(tokenizer, context, question, examples=()):
    """The exact text every system sees, thinking mode off."""
    return tokenizer.apply_chat_template(
        messages(context, question, examples),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


@torch.inference_mode()
def generate(model, tokenizer, prompts, batch_size=16, max_new_tokens=256):
    """Greedy decoding. Returns one dict per prompt, in the original order, and the seconds used."""
    model.eval()
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))  # less padding
    outputs = [None] * len(prompts)
    start = time.perf_counter()
    for at in range(0, len(order), batch_size):
        batch = order[at:at + batch_size]
        inputs = tokenizer([prompts[i] for i in batch], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(model.device)
        tokens = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )[:, inputs["input_ids"].shape[1]:]
        for i, row in zip(batch, tokens.tolist()):
            finished = tokenizer.eos_token_id in row
            n = row.index(tokenizer.eos_token_id) if finished else len(row)
            outputs[i] = {
                "text": tokenizer.decode(row[:n], skip_special_tokens=True),
                "tokens": n,
                "cut_off": not finished,
            }
    return outputs, time.perf_counter() - start
