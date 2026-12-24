from nl2sql.schema import extract_schema


def test_extracts_tables_columns_keys_and_hints(tiny_db):
    schema = extract_schema(tiny_db)
    assert schema.table_names == ["players", "teams", "team_goals"]  # tables first, then views

    players = schema.tables[0]
    assert [c.name for c in players.columns] == ["player_id", "name", "team_id", "joined", "goals"]
    assert players.columns[0].primary_key
    assert players.row_count == 5
    assert [(fk.column, fk.ref_table, fk.ref_column) for fk in players.foreign_keys] == [
        ("team_id", "teams", "team_id")
    ]
    assert players.date_ranges["joined"] == ("2022-11-30", "2024-06-21")
    assert len(players.sample_rows) == 3

    teams = schema.tables[1]
    assert teams.value_hints["league"] == ("North", "South")
    assert "name" not in teams.value_hints  # every value is unique -> not categorical
    assert schema.tables[2].kind == "view"


def test_prompt_includes_structure_and_optional_samples(tiny_db):
    schema = extract_schema(tiny_db)
    full = schema.to_prompt()
    assert "### table players (5 rows)" in full
    assert "- players.team_id -> teams.team_id" in full
    assert "allowed values: 'North', 'South'" in full
    assert "Sample rows:" in full and "Chloe" in full

    private = schema.to_prompt(include_samples=False)
    assert "### table players (5 rows)" in private
    assert "Sample rows:" not in private
    assert "Chloe" not in private and "North" not in private
