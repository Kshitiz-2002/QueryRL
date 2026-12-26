from queryrl.data import drop_repeats, drop_seen, reject_reason, second_context
from queryrl.sql_exec import execute, is_correct

CTX = ("CREATE TABLE city (id INT, name TEXT, pop INT); "
       "INSERT INTO city VALUES (1,'Rome',3),(2,'Oslo',1),(3,'Lima',10);")


def raw(sql, context=CTX):
    return {"sql_context": context, "sql": sql}


def test_filter_rules():
    assert reject_reason(raw("DELETE FROM city")) == "1_not_read_only"
    assert reject_reason(raw("SELECT nope FROM city")) == "2_does_not_run"
    assert reject_reason(raw("SELECT name FROM city WHERE pop > 99")) == "3_empty_or_null"
    assert reject_reason(raw("SELECT MAX(pop) FROM city WHERE pop > 99")) == "3_empty_or_null"
    assert reject_reason(raw("SELECT id, name, pop FROM city")) == "4_trivial_query_matches"
    assert reject_reason(raw("SELECT name FROM city WHERE pop > 2")) is None


def test_overlap_uses_question_or_tables():
    a = {"question": "How many cities?", "context": CTX}
    same_question = {"question": "how many cities", "context": "CREATE TABLE z (a INT);"}
    same_tables = {"question": "Other", "context": CTX.replace("Rome", "Bern")}
    new = {"question": "Other", "context": "CREATE TABLE z (a INT);"}
    assert drop_seen([same_question, same_tables, new], [a]) == [new]
    assert drop_repeats([a, same_question, same_tables]) == [a]


def test_second_database_catches_a_lucky_query():
    row = {"id": 1, "context": CTX, "sql": "SELECT name FROM city WHERE pop > 2"}
    context2 = second_context(row)
    lucky = "SELECT name FROM city WHERE id <> 2"
    assert is_correct(CTX, lucky, row["sql"]) and not is_correct(context2, lucky, row["sql"])
    assert second_context(row) == context2  # deterministic


def test_second_database_keeps_ids_unique():
    context2 = second_context({"id": 1, "context": CTX, "sql": "SELECT MAX(pop) FROM city"})
    ids = [r[0] for r in execute(context2, "SELECT id FROM city").rows]
    assert len(ids) == len(set(ids)) >= 6
