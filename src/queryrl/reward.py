"""The reward: run the SQL, compare the result. No AI judge."""

import re

from .sql_exec import execute, has_order_by, same_result

MATCH, RUNS, FAIL = 1.0, 0.1, 0.0
MAX_CHARS = 2000  # longer SQL than this scores 0


def extract_sql(text):
    """Take the first ```sql block if there is one, otherwise the whole text."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    block = re.search(r"```(?:sql|sqlite)?[ \t]*\n(.*?)(?:```|$)", text, re.S | re.I)
    return (block.group(1) if block else text).strip()


def score(completion, context, gold_sql):
    """Return the reward and its parts for one completion."""
    sql = extract_sql(completion)
    parts = {"sql": sql, "reward": FAIL, "match": 0, "runs": 0, "hardcoded": 0, "error": None}
    if not sql or len(sql) > MAX_CHARS or len(completion) > 2 * MAX_CHARS:
        parts["error"] = "too long" if sql else "no SQL"
        return parts
    pred = execute(context, sql)
    if not pred.ok:
        parts["error"] = pred.error
        return parts
    if not pred.reads_data:  # e.g. SELECT 42: the answer was copied, not queried
        parts.update(hardcoded=1, error="does not read a table")
        return parts
    gold = execute(context, gold_sql)
    match = gold.ok and same_result(gold.rows, pred.rows, has_order_by(gold_sql))
    parts.update(runs=1, match=int(match), reward=MATCH if match else RUNS)
    return parts
