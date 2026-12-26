"""Run SQL safely in a throwaway SQLite database, and compare results."""

import math
import re
import sqlite3
import time
from dataclasses import dataclass, field

TIME_LIMIT = 2.0  # seconds, for the setup script and the query separately
ROW_LIMIT = 1000

# What a query may do: select, read columns, call functions, recurse in a CTE.
QUERY_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}
# What the table definitions may never do. Everything else is needed to build tables.
SETUP_DENIED = {
    sqlite3.SQLITE_ATTACH,
    sqlite3.SQLITE_DETACH,
    sqlite3.SQLITE_PRAGMA,
    sqlite3.SQLITE_CREATE_VTABLE,
}


@dataclass
class Result:
    rows: list | None = None
    error: str | None = None
    columns: list = field(default_factory=list)
    reads_data: bool = False  # False for hard-coded answers such as SELECT 42

    @property
    def ok(self):
        return self.error is None


def _set_deadline(db, seconds):
    end = time.monotonic() + seconds
    db.set_progress_handler(lambda: time.monotonic() > end, 1000)


def open_database(context):
    """Build an in-memory database from CREATE/INSERT statements. Raises sqlite3.Error."""
    db = sqlite3.connect(":memory:")
    try:
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)  # no giant strings or blobs

        def allow_setup(action, arg1, arg2, *_):
            if action in SETUP_DENIED:
                return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_FUNCTION and arg2.lower() == "load_extension":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        db.set_authorizer(allow_setup)
        _set_deadline(db, TIME_LIMIT)
        db.executescript(context)
        return db
    except Exception:
        db.close()
        raise


def execute(context, sql):
    """Run one read-only query in a new database made from `context`."""
    try:
        db = open_database(context)
    except (sqlite3.Error, sqlite3.Warning, ValueError) as e:
        return Result(error=f"context: {e}")

    columns_read, functions = set(), set()

    def allow_query(action, arg1, arg2, *_):
        if action not in QUERY_ACTIONS:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION:
            functions.add(arg2.lower())
            if arg2.lower() == "load_extension":
                return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ:
            columns_read.add(arg2)  # "" when a table is used without naming a column
        return sqlite3.SQLITE_OK

    try:
        db.set_authorizer(allow_query)
        _set_deadline(db, TIME_LIMIT)
        cursor = db.execute(sql)  # sqlite3 itself rejects more than one statement
        if cursor.description is None:
            return Result(error="no statement")
        rows = cursor.fetchmany(ROW_LIMIT + 1)
        if len(rows) > ROW_LIMIT:
            return Result(error="too many rows")
        reads_data = any(columns_read) or ("" in columns_read and "count" in functions)
        return Result(rows, None, [d[0] for d in cursor.description], reads_data)
    except (sqlite3.Error, sqlite3.Warning, ValueError, OverflowError) as e:
        return Result(error=str(e))
    finally:
        db.close()


def _same_value(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
    return type(a) is type(b) and a == b


def _same_row(a, b):
    return len(a) == len(b) and all(map(_same_value, a, b))


def _sort_key(row):
    return [(0, v, "") if isinstance(v, (int, float)) else (1, 0, repr(v)) for v in row]


def same_result(a, b, ordered=False):
    """Compare two lists of rows, as a multiset unless `ordered`."""
    if len(a) != len(b):
        return False
    if ordered:
        return all(map(_same_row, a, b))
    left = sorted(b, key=_sort_key)
    for row in sorted(a, key=_sort_key):
        match = next((i for i, other in enumerate(left) if _same_row(row, other)), None)
        if match is None:
            return False
        left.pop(match)
    return True


_SKIP = re.compile(
    r"--[^\n]*|/\*.*?(?:\*/|$)|'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`[^`]*`|\[[^\]]*\]", re.S
)


def has_order_by(sql):
    """True if the outermost query has ORDER BY (not only a subquery or OVER clause)."""
    depth, outer = 0, []
    for char in _SKIP.sub(" ", sql):
        depth += char == "("
        if depth == 0:
            outer.append(char)
        depth -= char == ")"
    return re.search(r"\border\s+by\b", "".join(outer), re.I) is not None


def is_correct(context, sql, gold_sql):
    """Does `sql` give the same result as the correct query on this database?"""
    gold, pred = execute(context, gold_sql), execute(context, sql)
    return gold.ok and pred.ok and same_result(gold.rows, pred.rows, has_order_by(gold_sql))
