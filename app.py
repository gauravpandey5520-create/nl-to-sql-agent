"""Streamlit UI for the NL-to-SQL agent.  Run with:  streamlit run app.py"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import streamlit as st

from nl2sql.agent import AgentResult, SQLAgent
from nl2sql.charts import build_figure, choose_chart, format_metric, pretty_label
from nl2sql.db import QueryResult, is_sqlite_file, run_query
from nl2sql.demo import SAMPLE_QUESTIONS
from nl2sql.llm import PROVIDERS, LLMError, build_client
from nl2sql.prompts import LLMAnswer
from nl2sql.sample_db import DEFAULT_DB_PATH, GLOSSARY, ensure_sample_db
from nl2sql.schema import DatabaseSchema, extract_schema

SAMPLE_DB_LABEL = "Sample store (Northwind Online)"
UPLOAD_LABEL = "Upload a SQLite file"
INJECTION_QUESTION = next(q for q in SAMPLE_QUESTIONS if q.lower().startswith("ignore"))

st.set_page_config(page_title="NL-to-SQL Agent", page_icon="🗄️", layout="wide")


@st.cache_resource(show_spinner="Building the sample database...")
def sample_db_path() -> str:
    return str(ensure_sample_db(os.environ.get("NL2SQL_SAMPLE_DB") or DEFAULT_DB_PATH))


@st.cache_data(show_spinner=False)
def load_schema(db_path: str, mtime: float, immutable: bool) -> DatabaseSchema:
    return extract_schema(db_path, immutable=immutable)


@st.cache_data(show_spinner=False, max_entries=256, ttl=3600)
def cached_query(db_path: str, mtime: float, sql: str, max_rows: int, timeout_s: float,
                 immutable: bool) -> QueryResult:
    # Identical SQL on an unchanged database is answered from cache; errors are never cached.
    return run_query(db_path, sql, max_rows=max_rows, timeout_s=timeout_s, immutable=immutable)


def secret(*names: str) -> str:
    """Read a credential from Streamlit secrets (if a secrets file exists) or environment variables."""
    secret_files = [Path(".streamlit/secrets.toml"), Path(__file__).parent / ".streamlit" / "secrets.toml",
                    Path.home() / ".streamlit" / "secrets.toml"]
    has_secrets = any(p.is_file() for p in secret_files)
    for name in names:
        value = ""
        if has_secrets:
            try:
                value = str(st.secrets.get(name, "") or "")
            except Exception:  # malformed secrets file - fall back to the environment
                value = ""
        value = value or os.environ.get(name, "")
        if value:
            return value
    return ""


def save_upload(data: bytes) -> str | None:
    if not data.startswith(b"SQLite format 3\x00"):
        return None
    folder = Path(tempfile.gettempdir()) / "nl2sql_uploads"
    folder.mkdir(exist_ok=True)
    path = folder / f"{hashlib.sha256(data).hexdigest()[:16]}.db"
    if not path.exists():
        path.write_bytes(data)
    return str(path) if is_sqlite_file(path) else None


def render_schema(schema: DatabaseSchema) -> None:
    for table in schema.tables:
        rows = f"{table.row_count:,} rows" if table.row_count is not None else "? rows"
        icon = "👁️" if table.kind == "view" else "📄"
        with st.expander(f"{icon} {table.name} · {rows}"):
            fk_map = {fk.column: f"{fk.ref_table}.{fk.ref_column}" for fk in table.foreign_keys}
            lines = []
            for col in table.columns:
                marker = " 🔑" if col.primary_key else (f" → `{fk_map[col.name]}`" if col.name in fk_map else "")
                lines.append(f"- `{col.name}` <span style='opacity:.6'>{col.type or 'ANY'}</span>{marker}")
            st.markdown("\n".join(lines), unsafe_allow_html=True)


def render_result(result: AgentResult, key: str) -> None:
    if result.status == "blocked":
        st.error(f"🛡️ **Blocked by the safety guardrails.** {result.message}")
        if result.attempts:
            with st.expander("Show the rejected SQL"):
                st.code(result.attempts[-1].sql, language="sql")
                st.caption("This statement was never executed. The database connection is also read-only.")
        return
    if result.status == "declined":
        st.info(result.message)
        return
    if result.status == "error":
        st.error(result.message)
        if result.attempts:
            with st.expander("Show attempts"):
                for i, attempt in enumerate(result.attempts, start=1):
                    st.markdown(f"**Attempt {i}** - {attempt.error or 'ok'}")
                    st.code(attempt.sql, language="sql")
        return

    answer, df = result.answer, result.df
    if answer and answer.summary:
        st.markdown(answer.summary)
    spec = choose_chart(df, answer.chart_type if answer else "", answer.x_axis if answer else "",
                        answer.y_axis if answer else "", answer.title if answer else "")
    if df is None or df.empty:
        st.info("The query ran successfully but returned no rows.")
    elif spec.kind == "metric":
        st.metric(pretty_label(spec.y or ""), format_metric(df.iloc[0, 0]), border=True)
    else:
        figure = build_figure(spec, df)
        if figure is not None:
            chart_tab, table_tab = st.tabs(["📊 Chart", "🧾 Data"])
            with chart_tab:
                st.plotly_chart(figure, key=f"chart_{key}")
            with table_tab:
                st.dataframe(df, hide_index=True, key=f"table_{key}")
        else:
            st.dataframe(df, hide_index=True, key=f"table_{key}")

    rows = f"{len(df):,} row{'s' if len(df) != 1 else ''}" if df is not None else ""
    details = [rows, f"{result.elapsed_ms:,.0f} ms"]
    if result.truncated:
        details.append("results capped - add filters or a LIMIT to see specific rows")
    if result.self_corrected:
        fixes = len(result.attempts) - 1
        details.append(f"🔁 self-corrected after {fixes} failed attempt{'s' if fixes > 1 else ''}")
    st.caption(" · ".join(d for d in details if d))

    with st.expander("View generated SQL"):
        st.code(result.sql or "", language="sql")
        if result.self_corrected:
            st.markdown("**Earlier attempts that failed:**")
            for attempt in result.attempts[:-1]:
                st.caption(f"Error: {attempt.error}")
                st.code(attempt.sql, language="sql")
    if df is not None and not df.empty:
        st.download_button("⬇️ Download CSV", df.to_csv(index=False).encode("utf-8"),
                           file_name=f"query_result_{key}.csv", mime="text/csv", key=f"download_{key}")


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Setup")
    source = st.radio("Database", [SAMPLE_DB_LABEL, UPLOAD_LABEL], key="db_source")
    db_path: str | None = None
    immutable = False
    if source == SAMPLE_DB_LABEL:
        db_path = sample_db_path()
    else:
        upload = st.file_uploader("SQLite database (.db, .sqlite)", type=["db", "sqlite", "sqlite3"])
        if upload is not None:
            db_path = save_upload(upload.getvalue())
            immutable = True
            if db_path is None:
                st.error("That file is not a SQLite 3 database.")

    provider_key = st.selectbox("LLM provider", list(PROVIDERS), format_func=lambda k: PROVIDERS[k].label,
                                key="provider")
    provider = PROVIDERS[provider_key]
    st.caption(provider.help)
    model, api_key, base_url = "", "", ""
    if provider.kind != "demo":
        model = st.text_input("Model", value=provider.default_model, key=f"model_{provider_key}")
        stored_key = secret(*provider.key_env) if provider.key_env else ""
        typed_key = st.text_input(
            "API key" + ("" if provider.needs_key else " (optional)"), type="password", key=f"key_{provider_key}",
            placeholder="Loaded from secrets/environment" if stored_key else "Paste your key",
            help="Used only for this browser session - never written to disk or logged.",
        )
        api_key = typed_key or stored_key
        if provider_key in ("ollama", "custom"):
            default_url = provider.base_url or secret("OPENAI_COMPATIBLE_BASE_URL")
            base_url = st.text_input("Base URL", value=default_url, key=f"url_{provider_key}")

    with st.expander("Advanced settings"):
        max_rows = int(st.number_input("Max rows returned", min_value=10, max_value=5000, value=500, step=50))
        max_retries = st.slider("Self-correction attempts", 0, 3, 2)
        timeout_s = float(st.slider("Query time limit (seconds)", 1, 60, 10))
        share_samples = st.toggle("Share sample rows with the LLM", value=True,
                                  help="Sends 3 example rows per table plus allowed values of categorical "
                                       "columns. Turn off for sensitive data - only the structure is sent.")

    schema: DatabaseSchema | None = None
    if db_path:
        try:
            schema = load_schema(db_path, os.path.getmtime(db_path), immutable)
        except Exception as exc:  # unreadable/corrupt database
            st.error(f"Could not read this database: {exc}")
    if schema is not None:
        st.subheader("🗂️ Schema")
        render_schema(schema)

    if source == SAMPLE_DB_LABEL:
        st.subheader("💡 Try asking")
        for i, sample in enumerate(SAMPLE_QUESTIONS):
            label = f"🛡️ {sample}" if sample == INJECTION_QUESTION else sample
            if st.button(label, key=f"sample_{i}", width="stretch"):
                st.session_state.pending_question = sample

    if st.button("🗑️ Clear conversation", width="stretch"):
        st.session_state.messages = []

# --------------------------------------------------------------------------- main area
st.title("🗄️ Ask your database")
st.caption("Plain-English questions → validated, read-only SQL → answers, tables and charts.")

db_identity = f"{source}:{db_path}"
if st.session_state.get("db_identity") != db_identity:
    st.session_state.db_identity = db_identity
    st.session_state.messages = []
messages: list[dict] = st.session_state.setdefault("messages", [])

if schema is None:
    st.info("Upload a SQLite database in the sidebar to get started." if source == UPLOAD_LABEL
            else "The sample database is not available.")
    st.stop()

if not messages:
    with st.container(border=True):
        st.markdown(
            f"**Connected to:** {'the sample store database' if source == SAMPLE_DB_LABEL else 'your upload'} · "
            f"{len(schema.tables)} tables/views · read-only\n\n"
            "Ask a question below or pick an example from the sidebar. Every query is parsed and checked "
            "before it runs: only a single `SELECT` is allowed, writes/`PRAGMA`/`ATTACH` are blocked, the "
            "connection is read-only, and results are capped and time-limited. If SQLite reports an error, "
            "the agent sends it back to the model to fix the query automatically."
        )
        if provider.kind == "demo":
            st.caption("You are in demo mode - no API key needed for the sample questions.")

for index, message in enumerate(messages):
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            render_result(message["result"], str(index))

typed_question = st.chat_input("Ask a question about your data...")
question = typed_question or st.session_state.pop("pending_question", None)

if question:
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        result: AgentResult
        if provider.kind == "demo" and source != SAMPLE_DB_LABEL:
            result = AgentResult(question=question, status="declined",
                                 message="Demo mode only works with the sample database. Choose an LLM provider "
                                         "in the sidebar to query your own data.")
        else:
            try:
                llm = build_client(provider_key, model=model, api_key=api_key, base_url=base_url)
            except LLMError as exc:
                result = AgentResult(question=question, status="error", message=str(exc))
            else:
                path, mtime = db_path, os.path.getmtime(db_path)

                def execute(sql: str) -> QueryResult:
                    return cached_query(path, mtime, sql, max_rows, timeout_s, immutable)

                agent = SQLAgent(
                    llm, schema.to_prompt(include_samples=share_samples), execute,
                    glossary=GLOSSARY if source == SAMPLE_DB_LABEL else "",
                    max_retries=max_retries, max_rows=max_rows,
                )
                history: list[tuple[str, LLMAnswer]] = [
                    (m["result"].question, m["result"].answer) for m in messages
                    if m["role"] == "assistant" and m["result"].status == "ok" and m["result"].answer
                ]
                with st.spinner("Writing and checking SQL..."):
                    result = agent.ask(question, history)
        render_result(result, str(len(messages)))
    messages.append({"role": "assistant", "result": result})
