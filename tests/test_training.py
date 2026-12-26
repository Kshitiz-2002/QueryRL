"""SFT and GRPO on a CPU with a tiny random model: train, save, resume, reload, generate."""

import json

import pytest

from queryrl import train_grpo, train_sft
from queryrl.data import read_jsonl, write_jsonl
from queryrl.model import generate, load_model, load_tokenizer, prompt_text
from queryrl.train_common import load_config

TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"
CTX = "CREATE TABLE t (id INT, x INT); INSERT INTO t VALUES (1,5),(2,9);"
ROWS = [{"id": i, "question": f"What is x for id {i % 2 + 1}?", "context": CTX,
         "sql": f"SELECT x FROM t WHERE id = {i % 2 + 1}"} for i in range(8)]
SMALL = {"model": TINY, "max_steps": 2, "batch_size": 2, "grad_accum": 1, "save_steps": 1,
         "logging_steps": 1, "warmup_steps": 0, "lora_rank": 4}


@pytest.fixture(scope="module")
def sft_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("sft")
    train_sft.run(load_config("configs/sft.json", **SMALL), out, ROWS)
    return out


def test_sft_saves_and_reloads(sft_dir):
    assert (sft_dir / "log.csv").read_text().startswith("step")
    tokenizer = load_tokenizer(TINY)
    prompt = prompt_text(tokenizer, CTX, "How many rows?")
    outputs, _ = generate(load_model(TINY, sft_dir / "adapter"), tokenizer, [prompt] * 3, 2, 8)
    assert len(outputs) == 3 and outputs[0] == outputs[2]


def test_sft_resumes(sft_dir):
    train_sft.run(load_config("configs/sft.json", **{**SMALL, "max_steps": 3}), sft_dir, ROWS)
    state = json.loads((sft_dir / "checkpoint-3/trainer_state.json").read_text())
    assert [r["step"] for r in state["log_history"] if "loss" in r] == [1, 2, 3]


def test_grpo_from_the_sft_adapter(sft_dir, tmp_path):
    config = load_config("configs/grpo.json", **SMALL, num_generations=2, max_new_tokens=8,
                         adapter=str(sft_dir / "adapter"))
    train_grpo.run(config, tmp_path, ROWS)
    lines = (tmp_path / "completions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4 and {"step", "reward", "match", "runs"} <= json.loads(lines[0]).keys()
    assert (tmp_path / "adapter/adapter_model.safetensors").exists()


def test_prompt_has_thinking_off():
    text = prompt_text(load_tokenizer(TINY), CTX, "q")
    assert text.endswith("<think>\n\n</think>\n\n")


def test_steps_after_the_checkpoint_are_dropped(tmp_path):
    path = tmp_path / "completions.jsonl"
    write_jsonl(path, [{"step": s} for s in (0, 1, 2, 3)])
    train_grpo.drop_unsaved_steps(path, "outputs/x/checkpoint-2")  # steps 0 and 1 are saved
    assert [r["step"] for r in read_jsonl(path)] == [0, 1]
    train_grpo.drop_unsaved_steps(path, None)
    assert read_jsonl(path) == []
