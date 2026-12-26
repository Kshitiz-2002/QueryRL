import pytest

from queryrl.evaluate import save, score_output, summarise
from queryrl.stats import paired_bootstrap

CTX = "CREATE TABLE t (id INT, x INT); INSERT INTO t VALUES (1,5),(2,9);"
ROW = {"id": 1, "type": "basic SQL", "question": "q", "context": CTX,
       "context2": CTX + "INSERT INTO t VALUES (0,99);", "sql": "SELECT x FROM t WHERE id = 2"}


def scored(sql):
    return score_output(ROW, {"text": sql, "tokens": 5, "cut_off": False})


def test_lucky_query_passes_only_the_first_database():
    s = scored("SELECT MAX(x) FROM t")
    assert s["match"] == 1 and s["match_both"] == 0
    assert scored(ROW["sql"])["match_both"] == 1


def test_summary():
    s = summarise([scored(ROW["sql"]), scored("SELECT MAX(x) FROM t"), scored("nope")])
    assert (s["accuracy"], s["accuracy_both_databases"], s["valid_sql"]) == (0.6667, 0.3333, 0.6667)


def test_results_are_never_overwritten(tmp_path):
    rows = [scored(ROW["sql"])]
    save("a", "val", rows, summarise(rows), tmp_path)
    with pytest.raises(FileExistsError):
        save("a", "val", rows, summarise(rows), tmp_path)


def test_bootstrap():
    same = paired_bootstrap([1, 0, 1], [1, 0, 1])
    assert same == {"diff": 0, "low": 0, "high": 0}
    better = paired_bootstrap([1] * 80 + [0] * 20, [0] * 80 + [0] * 20)
    assert better["diff"] == pytest.approx(0.8) and 0.7 < better["low"] < better["high"] < 0.9
