"""Static safety checks for LLM-generated SQL, using sqlglot's syntax tree (not regexes or prompts).

A query is accepted only if it is exactly one statement whose root is a SELECT (or a UNION /
INTERSECT / EXCEPT of SELECTs, CTEs included) and whose tree contains no data- or schema-changing
node anywhere - which also catches tricks such as ``WITH x AS (DELETE ... RETURNING *) SELECT ...``
or ``SELECT ... INTO new_table``. A row LIMIT is then enforced on the outermost query.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from .db import DENIED_FUNCTIONS

logging.getLogger("sqlglot").setLevel(logging.ERROR)


def _node_types(*names: str) -> tuple[type[exp.Expression], ...]:
    # Some node classes were renamed across sqlglot releases; only use the ones that exist.
    return tuple(getattr(exp, n) for n in names if isinstance(getattr(exp, n, None), type))


FORBIDDEN_NODES = _node_types(
    "Insert", "Update", "Delete", "Merge", "Drop", "Create", "Alter", "AlterTable", "TruncateTable",
    "Command", "Pragma", "Attach", "Detach", "Transaction", "Commit", "Rollback", "Set", "Use",
    "Analyze", "Copy", "Into", "LoadData", "Grant", "Revoke", "Lock", "Describe",
)
ALLOWED_ROOTS = _node_types("Select", "Union", "Intersect", "Except", "SetOperation")


class SQLValidationError(ValueError):
    """The SQL could not be parsed or is not a single query (the LLM may be able to repair it)."""


class UnsafeSQLError(SQLValidationError):
    """The SQL tries to do something other than read data; it is never executed or retried."""


@dataclass(frozen=True)
class ValidatedSQL:
    sql: str
    original_sql: str
    limit_applied: bool


def _describe(node: exp.Expression) -> str:
    if isinstance(node, exp.Command):
        return str(node.this).upper()
    return node.key.upper()


def validate_sql(sql: str, *, max_rows: int = 500, dialect: str = "sqlite") -> ValidatedSQL:
    """Validate ``sql`` and return a version that is safe to execute, with a LIMIT of ``max_rows``."""
    text = (sql or "").strip()
    if not text:
        raise SQLValidationError("The query is empty.")
    try:
        statements = [s for s in sqlglot.parse(text, read=dialect) if s is not None]
    except ParseError as exc:
        raise SQLValidationError(f"SQL syntax error: {exc}") from exc
    if not statements:
        raise SQLValidationError("The query is empty.")
    if len(statements) > 1:
        raise UnsafeSQLError("Only a single SQL statement is allowed (found several separated by ';').")

    tree = statements[0]
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise UnsafeSQLError(f"Only read-only SELECT queries are allowed - found a {_describe(node)} operation.")
        if isinstance(node, exp.Func):
            name = (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()
            if name in DENIED_FUNCTIONS:
                raise UnsafeSQLError(f"The function {name}() is not allowed.")
    if not isinstance(tree, ALLOWED_ROOTS):
        raise UnsafeSQLError(f"Only SELECT queries are allowed - got a {_describe(tree)} statement.")

    limit_applied = False
    limit = tree.args.get("limit")
    if limit is None:
        tree = tree.limit(max_rows)
        limit_applied = True
    else:
        value = limit.expression
        if not (isinstance(value, exp.Literal) and value.is_int and int(value.this) <= max_rows):
            tree = tree.limit(max_rows)
            limit_applied = True

    return ValidatedSQL(sql=tree.sql(dialect=dialect, pretty=True), original_sql=text,
                        limit_applied=limit_applied)
