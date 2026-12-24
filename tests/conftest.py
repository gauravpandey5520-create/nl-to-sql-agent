from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from nl2sql.sample_db import build_sample_db


@pytest.fixture(scope="session")
def sample_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The full sample database, built once per test session in a folder whose name has spaces."""
    return build_sample_db(tmp_path_factory.mktemp("sample db") / "store.db")


@pytest.fixture
def tiny_db(tmp_path: Path) -> Path:
    path = tmp_path / "tiny db.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE teams (team_id INTEGER PRIMARY KEY, name TEXT NOT NULL, league TEXT);
        CREATE TABLE players (
            player_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            team_id INTEGER REFERENCES teams(team_id),
            joined TEXT,
            goals INTEGER
        );
        INSERT INTO teams VALUES (1, 'Comets', 'North'), (2, 'Rockets', 'South'), (3, 'Meteors', 'North');
        INSERT INTO players VALUES
            (1, 'Ana', 1, '2023-01-10', 12), (2, 'Ben', 1, '2023-03-02', 7), (3, 'Chloe', 2, '2024-06-21', 15),
            (4, 'Dev', 3, '2022-11-30', 3), (5, 'Eva', 2, '2024-02-14', 9);
        CREATE VIEW team_goals AS
            SELECT t.name AS team, SUM(p.goals) AS goals FROM teams t JOIN players p USING (team_id) GROUP BY t.name;
        """
    )
    conn.commit()
    conn.close()
    return path
