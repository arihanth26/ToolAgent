"""Read-only, bounded SQL execution over an in-memory SQLite fixture database.

Defense in depth (any one layer alone would block writes):
1. Lexical: single statement, must start with SELECT/WITH.
2. ``PRAGMA query_only = ON`` on the connection.
3. SQLite authorizer callback: only READ/SELECT/FUNCTION (allow-listed functions) are permitted.
4. Progress handler aborts statements that exceed a VM-instruction budget (no unbounded queries).
5. Row cap via ``fetchmany``.
"""

from __future__ import annotations

import re
import sqlite3
from typing import Any

_ALLOWED_FUNCS = {
    "count",
    "sum",
    "avg",
    "min",
    "max",
    "lower",
    "upper",
    "length",
    "round",
    "abs",
    "coalesce",
    "ifnull",
    "substr",
    "date",
    "datetime",
    "julianday",
    "strftime",
    "group_concat",
    "instr",
    "trim",
    "replace",
    "cast",
    "nullif",
    "iif",
    "total",
    "printf",
    "like",
    "glob",
}
_START_RE = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)


class SQLPolicyError(ValueError):
    pass


def _authorizer(action: int, arg1: str | None, arg2: str | None, db: str | None, trigger: str | None) -> int:
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in _ALLOWED_FUNCS:
        return sqlite3.SQLITE_OK
    if action == getattr(sqlite3, "SQLITE_RECURSIVE", -1):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def check_sql(sql: str) -> str:
    stmt = sql.strip().rstrip(";").strip()
    if not stmt:
        raise SQLPolicyError("empty query")
    if ";" in stmt:
        raise SQLPolicyError("only a single statement is allowed")
    if not _START_RE.match(stmt):
        raise SQLPolicyError("only read-only SELECT queries are allowed")
    return stmt


class ReadOnlyDatabase:
    def __init__(self, tables: dict[str, list[dict[str, Any]]], max_vm_steps: int = 2_000_000) -> None:
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.max_vm_steps = max_vm_steps
        self.schemas: dict[str, list[tuple[str, str]]] = {}
        for name, rows in tables.items():
            cols = list(rows[0].keys())
            types = [_sql_type(rows[0][c]) for c in cols]
            self.schemas[name] = list(zip(cols, types, strict=True))
            self.conn.execute(
                f"CREATE TABLE {name} ({', '.join(f'{c} {t}' for c, t in zip(cols, types, strict=True))})"
            )
            self.conn.executemany(
                f"INSERT INTO {name} VALUES ({', '.join('?' for _ in cols)})",
                [tuple(r[c] for c in cols) for r in rows],
            )
        self.conn.commit()
        self.conn.execute("PRAGMA query_only = ON")
        self.conn.set_authorizer(_authorizer)

    def query(self, sql: str, max_rows: int = 50) -> dict[str, Any]:
        stmt = check_sql(sql)
        steps = {"n": 0}

        def progress() -> int:
            steps["n"] += 1
            return 1 if steps["n"] * 1000 > self.max_vm_steps else 0

        self.conn.set_progress_handler(progress, 1000)
        try:
            cur = self.conn.execute(stmt)
            rows = cur.fetchmany(max_rows + 1)
            cols = [d[0] for d in cur.description or []]
        except sqlite3.DatabaseError as e:
            msg = str(e)
            if "interrupted" in msg:
                raise SQLPolicyError("query exceeded execution budget") from e
            if "not authorized" in msg or "readonly" in msg:
                raise SQLPolicyError(f"query blocked by read-only policy: {msg}") from e
            raise SQLPolicyError(f"sql error: {msg}") from e
        finally:
            self.conn.set_progress_handler(None, 0)
        truncated = len(rows) > max_rows
        rows = rows[:max_rows]
        return {
            "columns": cols,
            "rows": [list(r) for r in rows],
            "row_count": len(rows),
            "truncated": truncated,
        }


def _sql_type(v: Any) -> str:
    if isinstance(v, (bool, int)):
        return "INTEGER"
    if isinstance(v, float):
        return "REAL"
    return "TEXT"
