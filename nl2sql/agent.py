"""The agent loop: question -> LLM -> guardrails -> read-only execution -> self-correction."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

import pandas as pd

from .db import QueryBlockedError, QueryError, QueryResult
from .llm import LLMClient, LLMError
from .prompts import OUTPUT_SCHEMA, LLMAnswer, build_messages, build_repair_message, build_system_prompt
from .validator import SQLValidationError, UnsafeSQLError, validate_sql

MAX_QUESTION_CHARS = 1000
Status = Literal["ok", "declined", "blocked", "error"]
Executor = Callable[[str], QueryResult]


@dataclass(frozen=True)
class Attempt:
    sql: str
    error: str | None = None


@dataclass
class AgentResult:
    question: str
    status: Status
    answer: LLMAnswer | None = None
    sql: str | None = None
    df: pd.DataFrame | None = None
    message: str = ""
    truncated: bool = False
    attempts: list[Attempt] = field(default_factory=list)
    elapsed_ms: float = 0.0

    @property
    def self_corrected(self) -> bool:
        return self.status == "ok" and len(self.attempts) > 1


class SQLAgent:
    """Turns questions into validated, read-only SQL and runs it, repairing failed queries."""

    def __init__(
        self,
        llm: LLMClient,
        schema_prompt: str,
        executor: Executor,
        *,
        glossary: str = "",
        max_retries: int = 2,
        max_rows: int = 500,
        history_turns: int = 3,
        dialect: str = "SQLite",
        today: date | None = None,
    ):
        self.llm = llm
        self.executor = executor
        self.max_retries = max(0, max_retries)
        self.max_rows = max_rows
        self.history_turns = max(0, history_turns)
        self.system_prompt = build_system_prompt(schema_prompt, glossary=glossary, dialect=dialect, today=today)

    def ask(self, question: str, history: Sequence[tuple[str, LLMAnswer]] = ()) -> AgentResult:
        started = time.perf_counter()
        question = (question or "").strip()

        def finish(status: Status, **kwargs) -> AgentResult:
            return AgentResult(question=question, status=status,
                               elapsed_ms=(time.perf_counter() - started) * 1000, **kwargs)

        if not question:
            return finish("error", message="Please type a question.")
        if len(question) > MAX_QUESTION_CHARS:
            return finish("error", message=f"Please keep questions under {MAX_QUESTION_CHARS} characters.")

        recent = list(history)[-self.history_turns:] if self.history_turns else []
        messages = build_messages(recent, question)
        attempts: list[Attempt] = []
        answer: LLMAnswer | None = None
        error = ""

        for _ in range(self.max_retries + 1):
            try:
                answer = LLMAnswer.from_dict(self.llm.generate(self.system_prompt, messages, OUTPUT_SCHEMA))
            except LLMError as exc:
                return finish("error", answer=answer, attempts=attempts, message=str(exc))

            if not answer.sql:
                message = answer.summary or "The model could not answer this question from the database."
                return finish("declined", answer=answer, attempts=attempts, message=message)

            try:
                validated = validate_sql(answer.sql, max_rows=self.max_rows)
            except UnsafeSQLError as exc:
                attempts.append(Attempt(answer.sql, str(exc)))
                return finish("blocked", answer=answer, attempts=attempts, message=str(exc))
            except SQLValidationError as exc:
                error = str(exc)
            else:
                try:
                    result = self.executor(validated.sql)
                except QueryBlockedError as exc:
                    attempts.append(Attempt(validated.sql, str(exc)))
                    return finish("blocked", answer=answer, attempts=attempts, message=str(exc))
                except (QueryError, sqlite3.Error) as exc:
                    error = str(exc)
                else:
                    attempts.append(Attempt(validated.sql))
                    capped = validated.limit_applied and len(result.df) >= self.max_rows
                    return finish("ok", answer=answer, sql=validated.sql, df=result.df, attempts=attempts,
                                  truncated=result.truncated or capped)

            attempts.append(Attempt(answer.sql, error))
            messages = [
                *messages,
                {"role": "assistant", "content": answer.to_json()},
                {"role": "user", "content": build_repair_message(error)},
            ]

        fixes = self.max_retries
        return finish(
            "error", answer=answer, attempts=attempts,
            message=f"The query still failed after {fixes} automatic fix{'es' if fixes != 1 else ''}: {error}",
        )
