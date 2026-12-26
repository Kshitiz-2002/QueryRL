"""The reward must not be easy to trick."""

import pytest

from queryrl.reward import extract_sql, score

CTX = "CREATE TABLE t (id INT, x INT); INSERT INTO t VALUES (1,10),(2,32),(3,5);"
GOLD = "SELECT SUM(x) FROM t WHERE id < 3"  # 42


def reward(text):
    return score(text, CTX, GOLD)["reward"]


@pytest.mark.parametrize("text", [
    GOLD, GOLD + ";", f"```sql\n{GOLD}\n```", f"Here you go:\n```sql\n{GOLD};\n```\nDone.",
    f"<think>\n\n</think>\n\n{GOLD}", "SELECT SUM(x) AS total FROM t WHERE id IN (1, 2)",
])
def test_correct(text):
    assert reward(text) == 1.0


@pytest.mark.parametrize("text", ["SELECT * FROM t", "SELECT SUM(x) FROM t",
                                  "SELECT COUNT(*) FROM t"])
def test_runs_but_wrong(text):
    assert reward(text) == 0.1


@pytest.mark.parametrize("text", [
    "SELECT 42",                                   # hard-coded value
    "SELECT 42 FROM t LIMIT 1",                    # names a table but reads no column
    "WITH a(v) AS (VALUES (42)) SELECT v FROM a",  # hard-coded in a CTE
    f"{GOLD}; {GOLD}",                             # several statements
    "SELECT 1; DROP TABLE t",
    f"-- {GOLD}", f"/* {GOLD} */",                 # hidden in a comment
    GOLD + " " * 3000 + "-- x",                    # very long
    GOLD + "\n" + "-- padding\n" * 500,
    "", "I don't know", "DELETE FROM t", "SELECT nope FROM t",
])
def test_tricks_score_zero(text):
    assert reward(text) == 0.0


def test_parts_are_reported():
    parts = score("SELECT 42", CTX, GOLD)
    assert parts["hardcoded"] == 1 and parts["match"] == 0


def test_extract_takes_first_block():
    assert extract_sql("```sql\nSELECT 1\n```\n```sql\nSELECT 2\n```") == "SELECT 1"
