"""Load gretelai/synthetic_text_to_sql, filter it, and make fixed splits.

    python -m queryrl.data            # writes data/processed/*.jsonl and results/data_report.json
"""

import argparse
import json
import random
import re
import sqlite3
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .sql_exec import execute, open_database, same_result

DATASET = "gretelai/synthetic_text_to_sql"
REVISION = "740ab236e64503fba51be1101df7a1be83bf455d"
RAW, PROCESSED = Path("data/raw"), Path("data/processed")
SIZES = {"sft": 8000, "grpo": 2000, "val": 300, "test": 500}
SEED = 0


def load_raw(split):
    """Rows of the original dataset, downloaded once into data/raw."""
    import pandas as pd

    path = RAW / f"{split}.parquet"
    if not path.exists():
        from huggingface_hub import hf_hub_download

        name = f"synthetic_text_to_sql_{split}.snappy.parquet"
        source = hf_hub_download(DATASET, name, repo_type="dataset", revision=REVISION)
        RAW.mkdir(parents=True, exist_ok=True)
        path.write_bytes(Path(source).read_bytes())
    return pd.read_parquet(path).to_dict("records")


def table_columns(context):
    """{table: [columns]} for a context that is known to run."""
    db = open_database(context)
    try:
        db.set_authorizer(None)
        names = [r[0] for r in db.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table','view') "
            "AND name NOT LIKE 'sqlite_%'")]
        return {n: [r[1] for r in db.execute(f"PRAGMA table_info({quote_name(n)})")] for n in names}
    finally:
        db.close()


def quote_name(name):
    return '"' + name.replace('"', '""') + '"'


def trivial_queries(context):
    """Queries that need no understanding of the question."""
    for table, columns in table_columns(context).items():
        t = quote_name(table)
        yield f"SELECT * FROM {t}"
        yield f"SELECT COUNT(*) FROM {t}"
        for column in columns:
            yield f"SELECT {quote_name(column)} FROM {t}"


def reject_reason(row):
    """The first filter rule the example breaks, or None if it is kept."""
    context, sql = row["sql_context"], row["sql"]
    first_word = re.match(r"\s*(\w+)", sql)
    if not first_word or first_word.group(1).upper() not in ("SELECT", "WITH"):
        return "1_not_read_only"
    gold = execute(context, sql)
    if not gold.ok:
        return "2_does_not_run"
    if not any(value is not None for r in gold.rows for value in r):
        return "3_empty_or_null"
    for query in trivial_queries(context):
        trivial = execute(context, query)
        if trivial.ok and same_result(gold.rows, trivial.rows):
            return "4_trivial_query_matches"
    return None


def normalise(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def schema_key(context):
    """The CREATE statements only, so the same tables with other rows still count as the same."""
    creates = re.findall(r"create\s+(?:table|view).*?(?:;|$)", context, re.I | re.S)
    return normalise(" ".join(sorted(creates)))


def filter_rows(rows, workers=8):
    """Return kept rows (in our own format) and a count per rule."""
    with ProcessPoolExecutor(workers) as pool:
        reasons = list(pool.map(reject_reason, rows, chunksize=200))
    kept = [
        {
            "id": int(r["id"]),
            "question": r["sql_prompt"],
            "context": r["sql_context"],
            "sql": r["sql"],
            "type": r["sql_complexity"],
        }
        for r, reason in zip(rows, reasons)
        if reason is None
    ]
    counts = {"input": len(rows), "kept": len(kept)}
    counts.update(sorted(Counter(r for r in reasons if r).items()))
    return kept, counts


def drop_seen(rows, seen):
    """Remove rows whose question or table definitions appear in `seen`."""
    questions = {normalise(r["question"]) for r in seen}
    schemas = {schema_key(r["context"]) for r in seen}
    return [
        r for r in rows
        if normalise(r["question"]) not in questions and schema_key(r["context"]) not in schemas
    ]


def drop_repeats(rows):
    """Keep one row per question and per set of table definitions."""
    kept, questions, schemas = [], set(), set()
    for r in rows:
        q, s = normalise(r["question"]), schema_key(r["context"])
        if q not in questions and s not in schemas:
            kept.append(r)
            questions.add(q)
            schemas.add(s)
    return kept


# --- second database -------------------------------------------------------------------------

def _changed(value, rng):
    """A new value of the same kind."""
    if isinstance(value, int):
        return value + rng.choice([-2, -1, 1, 2, 3, 10])
    if isinstance(value, float):
        return round(value * rng.uniform(0.5, 1.5), 2)
    if isinstance(value, str):
        date = re.match(r"(\d{4})(-\d\d.*)$", value, re.S)
        if date:
            return f"{int(date.group(1)) + rng.choice([-1, 1])}{date.group(2)}"
        return value + " Two"
    return value


def _change_statements(context, rng):
    """UPDATE and INSERT statements that alter the data but keep it plausible."""
    db = open_database(context)
    out = []
    try:
        db.set_authorizer(None)

        def quote(value):
            return db.execute("SELECT quote(?)", (value,)).fetchone()[0]

        tables = [r[0] for r in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        for table in tables:
            t = quote_name(table)
            info = db.execute(f"PRAGMA table_info({t})").fetchall()
            columns = [c[1] for c in info]
            try:
                rows = db.execute(f"SELECT rowid, * FROM {t}").fetchall()
            except sqlite3.Error:  # WITHOUT ROWID table
                continue
            if not rows:
                continue
            # Ids link tables together, so they are only ever copied, never changed.
            is_id = [bool(c[5]) or c[1].lower().endswith("id") for c in info]
            values = [[r[i + 1] for r in rows] for i in range(len(columns))]
            # A table's own id stays unique, even if the definition doesn't declare a key.
            is_key = [all(isinstance(v, int) for v in values[i]) and
                      (bool(c[5]) or (i == 0 and is_id[i] and len(set(values[i])) == len(rows)))
                      for i, c in enumerate(info)]

            def draw(i):
                value = rng.choice(values[i])
                return value if is_id[i] or rng.random() < 0.6 else _changed(value, rng)

            for row in rows:
                for i, name in enumerate(columns):
                    if not is_id[i] and rng.random() < 0.3:
                        out.append(f"UPDATE OR IGNORE {t} SET {quote_name(name)}={quote(draw(i))} "
                                   f"WHERE rowid={row[0]};")
            for n in range(max(3, len(rows))):
                new = [max(values[i]) + n + 1 if is_key[i] else draw(i)
                       for i in range(len(columns))]
                names = ", ".join(map(quote_name, columns))
                out.append(f"INSERT OR IGNORE INTO {t} ({names}) VALUES "
                           f"({', '.join(map(quote, new))});")
    finally:
        db.close()
    return out


def second_context(row, tries=30):
    """The same tables with altered values and extra rows.

    Prefers a version where the correct query still returns rows and the result changed.
    Returns None if no version works.
    """
    original = execute(row["context"], row["sql"])
    fallback = None
    for attempt in range(tries):
        rng = random.Random(f"{row['id']}-{attempt}")
        try:
            changes = _change_statements(row["context"], rng)
        except (sqlite3.Error, ValueError):
            return None
        context = row["context"].rstrip().rstrip(";") + ";\n" + "\n".join(changes)
        gold = execute(context, row["sql"])
        if not changes or not gold.ok or not any(v is not None for r in gold.rows for v in r):
            continue
        if not same_result(gold.rows, original.rows):
            return context
        fallback = fallback or context
    return fallback


# --- files -----------------------------------------------------------------------------------

def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_split(name):
    return read_jsonl(PROCESSED / f"{name}.jsonl")


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    raw_train, raw_test = load_raw("train"), load_raw("test")
    train, train_counts = filter_rows(raw_train)
    test, test_counts = filter_rows(raw_test)

    # Compare with ALL original train rows, not only the ones we use.
    all_train = [{"question": r["sql_prompt"], "context": r["sql_context"]} for r in raw_train]
    clean_test = drop_repeats(drop_seen(test, all_train))
    rng = random.Random(SEED)
    rng.shuffle(clean_test)
    rng.shuffle(train)
    train = drop_repeats(train)  # so val, sft and grpo never share a question or schema

    n_val, n_grpo, n_sft = SIZES["val"], SIZES["grpo"], SIZES["sft"]
    splits = {
        "val": train[:n_val],
        "grpo": train[n_val:n_val + n_grpo],
        "sft": train[n_val + n_grpo:n_val + n_grpo + n_sft],
        "test": clean_test[:SIZES["test"]],
    }
    for name in ("val", "test"):
        for row in splits[name]:
            row["context2"] = second_context(row)
    for name, rows in splits.items():
        write_jsonl(PROCESSED / f"{name}.jsonl", rows)

    report = {
        "dataset": DATASET,
        "revision": REVISION,
        "train_filter": train_counts,
        "test_filter": test_counts,
        "test_after_removing_train_overlap": len(clean_test),
        "train_after_removing_repeats": len(train),
        "splits": {k: len(v) for k, v in splits.items()},
        "query_types": {k: dict(Counter(r["type"] for r in v).most_common())
                        for k, v in splits.items()},
        "no_second_database": {k: sum(r["context2"] is None for r in splits[k])
                               for k in ("val", "test")},
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/data_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
