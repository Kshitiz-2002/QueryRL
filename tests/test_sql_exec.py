import time

import pytest

from queryrl.sql_exec import execute, has_order_by, is_correct, same_result

CTX = "CREATE TABLE t (id INT, name TEXT, x REAL); INSERT INTO t VALUES (1,'a',1.5),(2,'b',2.5);"


def test_runs_a_query():
    r = execute(CTX, "SELECT name FROM t WHERE id = 2")
    assert r.rows == [("b",)] and r.ok and r.reads_data


@pytest.mark.parametrize("sql", [
    "DELETE FROM t", "INSERT INTO t VALUES (3,'c',1)", "UPDATE t SET x = 0", "DROP TABLE t",
    "CREATE TABLE u (a INT)", "ATTACH DATABASE 'x.db' AS x", "PRAGMA table_info(t)",
    "SELECT * FROM pragma_table_info('t')", "SELECT load_extension('x')", "VACUUM INTO 'x.db'",
    "SELECT 1; SELECT 2", "SELECT * FROM t; DROP TABLE t", "", "-- SELECT * FROM t", "BEGIN",
    "/* SELECT 1 */", "SELECT nope FROM t", "SELECT \x00", "SELECT zeroblob(100000000)",
])
def test_rejects(sql):
    assert not execute(CTX, sql).ok


@pytest.mark.parametrize("ctx", ["ATTACH DATABASE 'x.db' AS x;", "PRAGMA journal_mode=OFF;",
                                 "SELECT load_extension('x');", "VACUUM INTO 'x.db';"])
def test_context_cannot_leave_memory(ctx, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert not execute(ctx, "SELECT 1").ok
    assert not list(tmp_path.iterdir())


def test_endless_query_is_stopped():
    start = time.monotonic()
    sql = "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM c) SELECT count(*) FROM c"
    assert not execute(CTX, sql).ok
    assert time.monotonic() - start < 5


def test_row_limit():
    sql = "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM c) SELECT n FROM c"
    assert execute(CTX, sql).error == "too many rows"


def test_same_result():
    assert same_result([(1, "a"), (2, "b")], [(2, "b"), (1, "a")])
    assert not same_result([(1,), (2,)], [(2,), (1,)], ordered=True)
    assert not same_result([(1,), (1,), (2,)], [(1,), (2,), (2,)])  # counts matter
    assert same_result([(0.1 + 0.2,)], [(0.3,)])
    assert same_result([(3,)], [(3.0,)])
    assert not same_result([(3,)], [("3",)])
    assert not same_result([(None,)], [(0,)])
    assert not same_result([(1, 2)], [(1,)])
    assert same_result([(None, 1), ("a", 2)], [("a", 2), (None, 1)])


def test_has_order_by():
    assert has_order_by("SELECT a FROM t order  by a")
    assert not has_order_by("SELECT RANK() OVER (ORDER BY a) FROM t")
    assert not has_order_by("SELECT a FROM (SELECT a FROM t ORDER BY a)")
    assert not has_order_by("SELECT 'order by' FROM t -- order by a")


def test_is_correct_ignores_column_names():
    assert is_correct(CTX, "SELECT name AS n FROM t", "SELECT name FROM t")
