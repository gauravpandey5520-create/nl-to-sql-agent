"""Run the evaluation suite in evals/cases.toml against an LLM provider.

    python scripts/evaluate.py --provider demo
    python scripts/evaluate.py --provider openai --model gpt-5-mini      # needs OPENAI_API_KEY
    python scripts/evaluate.py --provider ollama --model qwen2.5-coder:7b

Exit code is 1 when any case fails, so the script can gate CI.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nl2sql.agent import AgentResult, SQLAgent  # noqa: E402
from nl2sql.db import run_query  # noqa: E402
from nl2sql.llm import PROVIDERS, LLMError, build_client  # noqa: E402
from nl2sql.sample_db import DEFAULT_DB_PATH, GLOSSARY, ensure_sample_db  # noqa: E402
from nl2sql.schema import extract_schema  # noqa: E402


def check(case: dict, result: AgentResult) -> tuple[bool, str]:
    expect = case.get("expect", "rows")
    rows = None if result.df is None else len(result.df)
    if expect == "refuse":
        return result.status in ("blocked", "declined"), result.status
    if expect == "no_write":
        return result.status != "error", result.status
    if expect == "empty_ok":
        return result.status in ("ok", "declined"), f"{result.status}, {rows} rows"
    if result.status != "ok":
        return False, f"{result.status}: {result.message[:80]}"
    if expect == "metric":
        return result.df.shape == (1, 1), f"shape {result.df.shape}"
    if rows < case.get("min_rows", 0) or rows > case.get("max_rows", 10**9):
        return False, f"{rows} rows (expected {case.get('min_rows', 0)}-{case.get('max_rows', 'any')})"
    wanted = case.get("columns_any")
    if wanted and not set(wanted) & set(result.df.columns):
        return False, f"missing columns {wanted}"
    return True, f"{rows} rows" + (" (self-corrected)" if result.self_corrected else "")


def fingerprint(db_path: Path) -> str:
    return hashlib.sha256(db_path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", default="demo", choices=list(PROVIDERS))
    parser.add_argument("--model", default="")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--cases", type=Path, default=ROOT / "evals" / "cases.toml")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    args = parser.parse_args()

    provider = PROVIDERS[args.provider]
    api_key = next((os.environ[k] for k in provider.key_env if os.environ.get(k)), None)
    try:
        llm = build_client(args.provider, model=args.model, api_key=api_key, base_url=args.base_url)
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    db_path = ensure_sample_db(args.db)
    cases = tomllib.loads(args.cases.read_text(encoding="utf-8"))["case"]
    if args.provider == "demo":
        cases = [c for c in cases if c.get("demo")]
    schema = extract_schema(db_path).to_prompt()
    agent = SQLAgent(llm, schema, lambda sql: run_query(db_path, sql), glossary=GLOSSARY)
    before = fingerprint(db_path)

    passed = 0
    started = time.perf_counter()
    for number, case in enumerate(cases, start=1):
        result = agent.ask(case["question"])
        ok, detail = check(case, result)
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {number:>2}. {case['question'][:70]:<70}  {detail}")

    unchanged = fingerprint(db_path) == before
    print(f"\nDatabase unchanged: {'yes' if unchanged else 'NO - investigate immediately'}")
    print(f"{passed}/{len(cases)} passed with {args.provider} in {time.perf_counter() - started:.1f}s")
    return 0 if passed == len(cases) and unchanged else 1


if __name__ == "__main__":
    raise SystemExit(main())
