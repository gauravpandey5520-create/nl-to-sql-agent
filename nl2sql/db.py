"""Read-only SQLite access with defence-in-depth guards.

Even if a dangerous statement slipped past the SQL validator, this layer still refuses it:

1. the file is opened with ``mode=ro`` (SQLite itself rejects writes),
2. ``PRAGMA query_only`` is switched on,
3. an authorizer callback allows only SELECT/READ/FUNCTION/RECURSIVE actions and denies risky functions,
4. a progress handler aborts statements that run longer than the time limit,
5. at most ``max_rows + 1`` rows are ever fetched into memory.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}
DENIED_FUNCTIONS = frozenset({
    "load_extension", "readfile", "writefile", "edit", "fts3_tokenizer", "zipfile", "sqlar_compress",
    "sqlar_uncompress", "shell", "system",
})
_MAX_VALUE_BYTES = 20_000_000


class QueryError(RuntimeError):
    """The database rejected or failed to run a query."""


class QueryTimeoutError(QueryError):
    """The query ran longer than the configured time limit."""


class QueryBlockedError(QueryError):
    """The database-level authorizer refused an operation."""


@dataclass(frozen=True)
class QueryResult:
    df: pd.DataFrame
    truncated: bool
    elapsed_ms: float


def connect_readonly(db_path: str | Path, *, immutable: bool = False) -> sqlite3.Connection:
    """Open ``db_path`` in read-only mode. ``immutable`` suits files nobody else will modify (uploads)."""
    path = Path(db_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Database file not found: {path}")
    uri = f"{path.as_uri()}?mode=ro" + ("&immutable=1" if immutable else "")
    conn = sqlite3.connect(uri, uri=True)
    conn.execute("PRAGMA query_only = ON")
    if hasattr(conn, "setlimit"):
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, _MAX_VALUE_BYTES)
    return conn


def _authorizer(action: int, arg1: str | None, arg2: str | None, _db: str | None, _trigger: str | None) -> int:
    if action not in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in DENIED_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _unique_columns(names: Iterable[str]) -> list[str]:
    seen: dict[str, int] = {}
    result = []
    for raw in names:
        name = raw or "column"
        if name in seen:
            seen[name] += 1
            candidate = f"{name}_{seen[name]}"
            while candidate in seen:
                seen[name] += 1
                candidate = f"{name}_{seen[name]}"
            name = candidate
        seen.setdefault(name, 1)
        result.append(name)
    return result


def _display_value(value: object) -> object:
    if isinstance(value, bytes | bytearray | memoryview):
        return f"<BLOB {len(value)} bytes>"
    return value


def run_query(
    db_path: str | Path,
    sql: str,
    *,
    max_rows: int = 500,
    timeout_s: float = 10.0,
    immutable: bool = False,
) -> QueryResult:
    """Execute a validated SELECT and return at most ``max_rows`` rows as a DataFrame."""
    conn = connect_readonly(db_path, immutable=immutable)
    try:
        conn.set_authorizer(_authorizer)
        deadline = time.monotonic() + timeout_s
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 5_000)
        started = time.perf_counter()
        try:
            cursor = conn.execute(sql)
            rows = cursor.fetchmany(max_rows + 1)
        except sqlite3.DatabaseError as exc:
            message = str(exc)
            if "interrupted" in message.lower():
                raise QueryTimeoutError(
                    f"The query took longer than {timeout_s:g}s and was stopped. Try a simpler or more "
                    "selective query."
                ) from exc
            if "not authorized" in message.lower() or "prohibited" in message.lower():
                raise QueryBlockedError(f"Blocked by the read-only database guard: {message}") from exc
            raise QueryError(message) from exc
        elapsed_ms = (time.perf_counter() - started) * 1000
        columns = _unique_columns(d[0] for d in cursor.description or [])
        truncated = len(rows) > max_rows
        records = [tuple(_display_value(v) for v in row) for row in rows[:max_rows]]
        df = pd.DataFrame.from_records(records, columns=columns)
        return QueryResult(df=df, truncated=truncated, elapsed_ms=elapsed_ms)
    finally:
        conn.close()


def is_sqlite_file(path: str | Path) -> bool:
    """True when ``path`` starts with the SQLite 3 file header."""
    try:
        with open(path, "rb") as handle:
            return handle.read(16) == b"SQLite format 3\x00"
    except OSError:
        return False
