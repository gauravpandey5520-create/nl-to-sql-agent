# 🗄️ NL-to-SQL Agent

Ask questions about a SQLite database in plain English. An LLM writes the SQL, the app **proves the query is
read-only before it runs**, repairs its own mistakes, and turns the answer into a table, KPI or chart.

![Asking for the monthly revenue trend](docs/screenshots/monthly-revenue.png)

> Works out of the box in **demo mode** (no API key) on a bundled sample database. Plug in OpenAI,
> Anthropic Claude, Google Gemini or a local Ollama model to ask anything.

## Highlights

- **Plain English → SQL** with structured outputs: every answer is JSON with `sql`, `summary`, `chart_type`,
  `x_axis`, `y_axis` and `title` (strict JSON schema for OpenAI-compatible APIs, a forced tool call for Claude).
- **Defence-in-depth guardrails** - the model is never trusted to "only write SELECT":
  `sqlglot` syntax-tree validation, a read-only connection, an SQLite authorizer, a query time limit and a row cap.
- **Self-correction** - if SQLite rejects a query (`no such column`, syntax error, timeout), the error goes back
  to the model, which fixes the SQL automatically (up to 2 retries by default).
- **Automatic visualisation** - single values become KPI cards; bar, line, pie and scatter charts are chosen by the
  LLM and then *checked against the actual result* (columns exist, y is numeric, pie slices ≤ 12, ...), with
  heuristics as a fallback.
- **Schema-aware prompts** - tables, columns, primary/foreign keys, row counts, allowed values of categorical
  columns, date ranges and 3 sample rows per table. A privacy toggle sends structure only.
- **Business glossary** (a mini semantic layer) so "revenue" or "average order value" means the same thing every time.
- **Follow-up questions** - recent turns are sent as context ("now only for Germany").
- **Bring your own database** - upload any `.db`/`.sqlite` file.
- **Fast and tested** - cached query results, 116 automated tests (including headless UI tests) and an
  evaluation suite of tricky and adversarial questions.

## How it works

```mermaid
flowchart LR
    Q([Question]) --> P[Prompt builder<br/>schema + glossary + history]
    P --> L[LLM<br/>structured JSON]
    L -->|sql = empty| D([Declined with reason])
    L --> V{sqlglot<br/>validator}
    V -->|write / PRAGMA / ATTACH / multi-statement| B([🛡️ Blocked, never executed])
    V -->|syntax error| R[Repair prompt<br/>with the error]
    V -->|valid + LIMIT added| E[(Read-only SQLite<br/>authorizer · timeout · row cap)]
    E -->|SQLite error| R
    R --> L
    E -->|rows| C[Chart picker]
    C --> UI([Summary · chart · table · SQL · CSV])
```

| Safety layer | What it stops |
| --- | --- |
| `sqlglot` syntax tree (not regex) | Anything but one `SELECT` / `UNION` / CTE; any `INSERT`, `UPDATE`, `DELETE`, `DROP`, `CREATE`, `ALTER`, `PRAGMA`, `ATTACH`, `VACUUM`, transactions, `SELECT ... INTO`, writes hidden inside CTEs, and functions such as `load_extension()` / `writefile()` |
| `LIMIT` enforcement | Adds or caps the outermost `LIMIT` (500 by default) |
| `mode=ro` connection + `PRAGMA query_only` | SQLite itself refuses writes, even if the validator were bypassed |
| SQLite authorizer callback | Allows only read/select/function/recursive-CTE actions; denies `PRAGMA`, `ATTACH` and risky functions |
| Progress handler + row cap | Runaway queries are stopped after 10 s; at most *max rows* are ever loaded into memory |
| Prompt rules | The question is treated as data; off-topic, prompt-injection and "change the data" requests are declined |

![Self-correction after a wrong column name](docs/screenshots/self-correction.png)

![A prompt-injection attempt blocked by the guardrails](docs/screenshots/guardrails.png)

![Scatter plot of price vs. units sold, coloured by category](docs/screenshots/scatter.png)

## Quickstart

Requires Python 3.11+.

```bash
git clone https://github.com/gauravpandey5520-create/nl-to-sql-agent.git
cd nl-to-sql-agent
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at <http://localhost:8501> in **demo mode**. On first start it generates the sample database
(`data/store.db`, about one second). Click a question under **Try asking** in the sidebar.

## Use a real LLM

Choose a provider in the sidebar and paste an API key, or store it in an environment variable or in
`.streamlit/secrets.toml` (copy `.streamlit/secrets.toml.example`; the real file is git-ignored). Keys typed in
the sidebar live only in that browser session.

| Provider | Key variable | Default model (editable) |
| --- | --- | --- |
| OpenAI | `OPENAI_API_KEY` | `gpt-5-mini` |
| Anthropic Claude | `ANTHROPIC_API_KEY` | `claude-sonnet-4-5` |
| Google Gemini (free tier available) | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `gemini-2.5-flash` |
| Ollama (local, offline) | - | `qwen2.5-coder:7b` |
| Any OpenAI-compatible API (Groq, OpenRouter, LM Studio, vLLM, ...) | `OPENAI_COMPATIBLE_API_KEY` | set base URL + model |

For a fully local setup: install [Ollama](https://ollama.com), run `ollama pull qwen2.5-coder:7b`, then pick
**Ollama (local model)** in the sidebar.

## The sample database

`nl2sql/sample_db.py` generates **Northwind Online**, a fictional global e-commerce retailer, deterministically
(seeded). It covers 2022-2025 with growth, seasonality, Black-Friday spikes, channel shifts, cancellations and
returns:

| Table | Rows | Contents |
| --- | --- | --- |
| `customers` | 1,200 | name, email (`@example.com`), segment, city, country, region, signup date |
| `orders` | ~19,000 | customer, account manager, dates, status, channel, shipping country, fee |
| `order_items` | ~38,000 | product, quantity, price charged, discount |
| `products` | 120 | category, supplier, list price, unit cost, launch date, discontinued flag |
| `categories`, `suppliers`, `employees` | 8 / 20 / 22 | lookup tables (employees have a manager hierarchy) |

All names and companies are invented. The glossary given to the LLM defines *net revenue*, *gross profit*,
*average order value* and *units sold*.

## Testing and evaluation

```bash
pip install -r requirements-dev.txt
pytest                      # 116 tests: guardrails, DB guards, agent loop, LLM adapters, charts, UI (AppTest)
ruff check .
python scripts/evaluate.py --provider demo                   # offline
python scripts/evaluate.py --provider openai                 # needs OPENAI_API_KEY
python scripts/evaluate.py --provider ollama --model qwen2.5-coder:7b
```

`evals/cases.toml` contains 19 tricky questions: ambiguous wording, self-joins, division-by-zero traps, empty
results, off-topic requests and prompt-injection attempts. The harness also verifies that the database file is
byte-for-byte unchanged afterwards.

## Project structure

```
nl-to-sql-agent/
├── app.py                  # Streamlit UI (chat, sidebar, schema browser, charts)
├── nl2sql/
│   ├── agent.py            # generate → validate → execute → self-correct loop
│   ├── validator.py        # sqlglot safety checks + LIMIT enforcement
│   ├── db.py               # read-only connection, authorizer, timeout, row cap
│   ├── schema.py           # schema extraction → compact prompt text
│   ├── prompts.py          # system prompt, JSON output schema, message building
│   ├── llm.py              # OpenAI-compatible + Anthropic adapters, provider presets
│   ├── charts.py           # chart choice/validation + Plotly figures
│   ├── demo.py             # offline demo provider (curated answers)
│   └── sample_db.py        # deterministic sample database generator + glossary
├── evals/cases.toml        # evaluation questions
├── scripts/evaluate.py     # evaluation runner
├── tests/                  # pytest suite
└── .streamlit/             # theme + secrets template
```

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io) choose **New app**, select the repository and set the
   main file to `app.py`.
3. Optionally add API keys under **Advanced settings → Secrets** using the format in
   `.streamlit/secrets.toml.example`. Without keys the app runs in demo mode.

## Limitations

- Built for SQLite. The validator already takes a `dialect` argument, so other databases mainly need a new
  connection layer.
- LLMs can misread ambiguous questions. The summary always states the assumptions, and the SQL is one click away.
- With a real provider, the schema (and sample rows, unless switched off) are sent to that provider.
  Use the privacy toggle or a local Ollama model for sensitive data.
