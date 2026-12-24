import sqlite3

import pytest

from nl2sql.db import QueryBlockedError, QueryError, QueryTimeoutError, is_sqlite_file, run_query


def test_returns_dataframe(tiny_db):
    result = run_query(tiny_db, "SELECT name, goals FROM players ORDER BY goals DESC")
    assert list(result.df.columns) == ["name", "goals"]
    assert result.df.iloc[0]["name"] == "Chloe"
    assert not result.truncated


def test_row_cap_marks_truncation(tiny_db):
    result = run_query(tiny_db, "SELECT * FROM players", max_rows=2)
    assert len(result.df) == 2
    assert result.truncated


@pytest.mark.parametrize("sql", [
    "DELETE FROM players",
    "UPDATE teams SET name = 'x'",
    "DROP TABLE teams",
    "CREATE TABLE x (a)",
])
def test_writes_fail_even_without_the_validator(tiny_db, sql):
    with pytest.raises(QueryError):
        run_query(tiny_db, sql)
    conn = sqlite3.connect(tiny_db)
    assert conn.execute("SELECT COUNT(*) FROM players").fetchone()[0] == 5
    conn.close()


@pytest.mark.parametrize("sql", ["PRAGMA table_info(teams)", "ATTACH DATABASE ':memory:' AS other"])
def test_authorizer_blocks_non_read_actions(tiny_db, sql):
    with pytest.raises(QueryBlockedError):
        run_query(tiny_db, sql)


def test_authorizer_blocks_dangerous_functions(tiny_db):
    with pytest.raises(QueryError):
        run_query(tiny_db, "SELECT load_extension('x')")


def test_runaway_queries_time_out(tiny_db):
    endless = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT MAX(x) FROM n"
    with pytest.raises(QueryTimeoutError):
        run_query(tiny_db, endless, timeout_s=0.3)


def test_duplicate_column_names_are_made_unique(tiny_db):
    result = run_query(tiny_db, "SELECT p.team_id, t.team_id, p.name AS name, t.name AS name "
                                "FROM players p JOIN teams t USING (team_id)")
    assert list(result.df.columns) == ["team_id", "team_id_2", "name", "name_2"]


def test_sql_errors_are_reported(tiny_db):
    with pytest.raises(QueryError, match="no such column"):
        run_query(tiny_db, "SELECT salary FROM players")


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_query(tmp_path / "nope.db", "SELECT 1")


def test_sqlite_header_check(tiny_db, tmp_path):
    other = tmp_path / "notes.db"
    other.write_text("not a database")
    assert is_sqlite_file(tiny_db)
    assert not is_sqlite_file(other)
