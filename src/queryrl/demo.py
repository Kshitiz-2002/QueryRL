"""Demo: the base and the trained model side by side, on a CPU.

    QUERYRL_ADAPTER=outputs/sft-s0/adapter uvicorn queryrl.demo:app
"""

import os
import threading
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .evaluate import DEFAULT_MODEL
from .reward import extract_sql
from .sql_exec import execute

app = FastAPI(title="QueryRL demo")
lock = threading.Lock()  # one generation at a time


class Query(BaseModel):
    context: str = Field(max_length=6000)
    question: str = Field(min_length=1, max_length=500)


@lru_cache(maxsize=1)
def models():
    """One copy of the base weights; the adapter is switched off for the base answer."""
    from .model import load_model, load_tokenizer

    name = os.environ.get("QUERYRL_MODEL", DEFAULT_MODEL)
    adapter = os.environ.get("QUERYRL_ADAPTER")
    return load_tokenizer(name), load_model(name, adapter), bool(adapter)


def answers(context, question):
    """{system: raw model text}"""
    from .model import generate, prompt_text

    tokenizer, model, has_adapter = models()
    prompt = [prompt_text(tokenizer, context, question)]
    if not has_adapter:
        return {"base": generate(model, tokenizer, prompt)[0][0]["text"]}
    with model.disable_adapter():
        base = generate(model, tokenizer, prompt)[0][0]["text"]
    return {"base": base, "trained": generate(model, tokenizer, prompt)[0][0]["text"]}


@app.post("/ask")
def ask(query: Query):
    with lock:
        texts = answers(query.context, query.question)
    out = {}
    for name, text in texts.items():
        sql = extract_sql(text)
        result = execute(query.context, sql)
        rows = [[v.hex() if isinstance(v, bytes) else v for v in r] for r in result.rows or []]
        out[name] = {"sql": sql, "columns": result.columns, "rows": rows[:50],
                     "error": result.error}
    return out


@app.get("/", response_class=HTMLResponse)
def page():
    return (Path(__file__).parent / "demo.html").read_text(encoding="utf-8")
