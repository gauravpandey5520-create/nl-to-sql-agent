import pytest

from nl2sql.validator import SQLValidationError, UnsafeSQLError, validate_sql

ALLOWED = [
    "SELECT 1",
    "select name from teams where league = 'North'",
    "WITH g AS (SELECT team_id, SUM(goals) AS goals FROM players GROUP BY team_id) SELECT * FROM g",
    "SELECT name FROM teams UNION SELECT name FROM players",
    "SELECT name, RANK() OVER (ORDER BY goals DESC) AS r FROM players",
    "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 5) SELECT x FROM n",
    "SELECT * FROM (VALUES (1), (2))",
    "/* comment */ SELECT strftime('%Y', joined) AS year FROM players; ",
    "SELECT 'DROP TABLE teams' AS harmless_text",
]

BLOCKED = [
    "DROP TABLE teams",
    "DELETE FROM players",
    "UPDATE players SET goals = 0",
    "INSERT INTO teams VALUES (9, 'X', 'Y')",
    "INSERT INTO teams SELECT * FROM teams",
    "REPLACE INTO teams VALUES (1, 'X', 'Y')",
    "CREATE TABLE stolen AS SELECT * FROM players",
    "ALTER TABLE teams ADD COLUMN pwned TEXT",
    "PRAGMA writable_schema = 1",
    "PRAGMA table_info(teams)",
    "ATTACH DATABASE 'evil.db' AS evil",
    "DETACH DATABASE evil",
    "VACUUM",
    "VACUUM INTO 'copy.db'",
    "BEGIN TRANSACTION",
    "SELECT 1; DROP TABLE teams",
    "SELECT * FROM teams; SELECT * FROM players",
    "WITH d AS (DELETE FROM players RETURNING *) SELECT * FROM d",
    "SELECT * INTO backup FROM players",
    "SELECT load_extension('evil.so')",
    "SELECT writefile('out.txt', name) FROM teams",
    "SELECT readfile('/etc/passwd')",
    "REINDEX",
    "EXPLAIN SELECT 1",
]


@pytest.mark.parametrize("sql", ALLOWED)
def test_read_only_queries_are_allowed(sql):
    assert validate_sql(sql).sql


@pytest.mark.parametrize("sql", BLOCKED)
def test_dangerous_statements_are_blocked(sql):
    with pytest.raises(UnsafeSQLError):
        validate_sql(sql)


@pytest.mark.parametrize("sql", ["", "   ", ";", "-- just a comment"])
def test_empty_input_is_rejected(sql):
    with pytest.raises(SQLValidationError):
        validate_sql(sql)


def test_syntax_errors_are_repairable_not_unsafe():
    with pytest.raises(SQLValidationError) as info:
        validate_sql("SELECT name FROM teams WHERE (")
    assert not isinstance(info.value, UnsafeSQLError)


def test_limit_is_added_when_missing():
    result = validate_sql("SELECT name FROM teams ORDER BY name", max_rows=50)
    assert result.limit_applied
    assert result.sql.rstrip().endswith("LIMIT 50")


def test_small_limit_is_kept():
    result = validate_sql("SELECT name FROM teams LIMIT 5", max_rows=50)
    assert not result.limit_applied
    assert "LIMIT 5" in result.sql


def test_large_or_non_literal_limit_is_capped():
    assert "LIMIT 50" in validate_sql("SELECT name FROM teams LIMIT 100000", max_rows=50).sql
    assert "LIMIT 50" in validate_sql("SELECT name FROM teams LIMIT 10 + 90", max_rows=50).sql


def test_limit_applies_to_whole_union():
    result = validate_sql("SELECT name FROM teams UNION ALL SELECT name FROM players", max_rows=3)
    assert result.sql.rstrip().endswith("LIMIT 3")
