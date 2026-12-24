"""Extract a compact, LLM-friendly description of a SQLite database schema."""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

from .db import connect_readonly

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")
_TEXT_TYPES = ("CHAR", "CLOB", "TEXT")


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    not_null: bool
    primary_key: bool


@dataclass(frozen=True)
class ForeignKey:
    column: str
    ref_table: str
    ref_column: str


@dataclass(frozen=True)
class Table:
    name: str
    kind: str
    columns: tuple[Column, ...]
    foreign_keys: tuple[ForeignKey, ...]
    row_count: int | None
    sample_rows: tuple[tuple, ...] = ()
    value_hints: dict[str, tuple[str, ...]] = field(default_factory=dict)
    date_ranges: dict[str, tuple[str, str]] = field(default_factory=dict)


@dataclass(frozen=True)
class DatabaseSchema:
    tables: tuple[Table, ...]

    @property
    def table_names(self) -> list[str]:
        return [t.name for t in self.tables]

    def to_prompt(self, *, include_samples: bool = True, max_value_chars: int = 40) -> str:
        """Render the schema as text for the LLM. ``include_samples=False`` sends structure only."""
        parts: list[str] = []
        for table in self.tables:
            rows = f"{table.row_count:,} rows" if table.row_count is not None else "row count unknown"
            label = "view" if table.kind == "view" else "table"
            lines = [f"### {label} {table.name} ({rows})", "Columns:"]
            for col in table.columns:
                desc = f"- {col.name} {col.type or 'ANY'}"
                if col.primary_key:
                    desc += ", primary key"
                elif col.not_null:
                    desc += ", not null"
                if include_samples and col.name in table.value_hints:
                    values = ", ".join(_sql_literal(v, max_value_chars) for v in table.value_hints[col.name])
                    desc += f" - allowed values: {values}"
                if include_samples and col.name in table.date_ranges:
                    low, high = table.date_ranges[col.name]
                    desc += f" - ISO dates from '{low}' to '{high}'"
                lines.append(desc)
            if table.foreign_keys:
                lines.append("Foreign keys:")
                lines.extend(f"- {table.name}.{fk.column} -> {fk.ref_table}.{fk.ref_column}"
                             for fk in table.foreign_keys)
            if include_samples and table.sample_rows:
                lines.append("Sample rows:")
                lines.append(" | ".join(c.name for c in table.columns))
                lines.extend(" | ".join(_cell(v, max_value_chars) for v in row) for row in table.sample_rows)
            parts.append("\n".join(lines))
        return "\n\n".join(parts)


def _cell(value: object, limit: int) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bytes):
        return f"<BLOB {len(value)} bytes>"
    text = str(value).replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _sql_literal(value: str, limit: int) -> str:
    return "'" + _cell(value, limit).replace("'", "''") + "'"


def _timed(conn: sqlite3.Connection, sql: str, timeout_s: float) -> list[tuple] | None:
    """Run a helper query with its own time budget; return None if it is too slow or fails."""
    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 5_000)
    try:
        return conn.execute(sql).fetchall()
    except sqlite3.DatabaseError:
        return None
    finally:
        conn.set_progress_handler(None, 0)


def extract_schema(
    db_path: str | Path,
    *,
    sample_rows: int = 3,
    max_hint_values: int = 12,
    query_timeout_s: float = 2.0,
    immutable: bool = False,
) -> DatabaseSchema:
    """Read tables, views, columns, keys, row counts, sample rows and low-cardinality value hints."""
    conn = connect_readonly(db_path, immutable=immutable)
    try:
        objects = conn.execute(
            "SELECT name, type FROM sqlite_master WHERE type IN ('table', 'view') "
            "AND name NOT LIKE 'sqlite_%' ORDER BY type, name"
        ).fetchall()
        tables = []
        for name, kind in objects:
            q = quote_ident(name)
            columns = tuple(
                Column(name=r[1], type=(r[2] or "").upper(), not_null=bool(r[3]), primary_key=bool(r[5]))
                for r in conn.execute(f"PRAGMA table_info({q})").fetchall()
            )
            fks = tuple(
                ForeignKey(column=r[3], ref_table=r[2], ref_column=r[4] or "rowid")
                for r in conn.execute(f"PRAGMA foreign_key_list({q})").fetchall()
            )
            count = _timed(conn, f"SELECT COUNT(*) FROM {q}", query_timeout_s)
            samples = _timed(conn, f"SELECT * FROM {q} LIMIT {int(sample_rows)}", query_timeout_s) or []

            hints: dict[str, tuple[str, ...]] = {}
            date_ranges: dict[str, tuple[str, str]] = {}
            total_rows = count[0][0] if count else 0
            for idx, col in enumerate(columns):
                is_text = not col.type or any(t in col.type for t in _TEXT_TYPES)
                if col.primary_key or not is_text:
                    continue
                cq = quote_ident(col.name)
                if any(isinstance(row[idx], str) and _DATE_RE.match(row[idx]) for row in samples):
                    bounds = _timed(conn, f"SELECT MIN({cq}), MAX({cq}) FROM {q}", query_timeout_s)
                    if bounds and bounds[0][0] is not None:
                        date_ranges[col.name] = (str(bounds[0][0])[:10], str(bounds[0][1])[:10])
                    continue
                distinct = _timed(
                    conn,
                    f"SELECT DISTINCT {cq} FROM {q} WHERE {cq} IS NOT NULL LIMIT {max_hint_values + 1}",
                    query_timeout_s,
                )
                # Only hint genuinely categorical columns (fewer distinct values than rows).
                if distinct and len(distinct) <= max_hint_values and len(distinct) < total_rows:
                    values = sorted(str(r[0]) for r in distinct)
                    if all(len(v) <= 40 for v in values):
                        hints[col.name] = tuple(values)
            tables.append(Table(
                name=name, kind=kind, columns=columns, foreign_keys=fks,
                row_count=count[0][0] if count else None, sample_rows=tuple(tuple(r) for r in samples),
                value_hints=hints, date_ranges=date_ranges,
            ))
        tables.sort(key=lambda t: (t.kind != "table", t.name))
        return DatabaseSchema(tables=tuple(tables))
    finally:
        conn.close()
