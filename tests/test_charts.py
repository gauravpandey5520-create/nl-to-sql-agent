import pandas as pd
import pytest

from nl2sql.charts import build_figure, choose_chart, format_metric, is_temporal, pretty_label

COUNTRIES = pd.DataFrame({"country": ["US", "France", "UK"], "region": ["NA", "EU", "EU"],
                          "revenue": [10.0, 7.5, 5.0]})


def test_single_value_is_a_metric():
    spec = choose_chart(pd.DataFrame({"net_revenue": [123.4]}), "bar", "x", "net_revenue")
    assert spec.kind == "metric" and spec.y == "net_revenue"


def test_valid_llm_suggestion_is_used_with_colour():
    spec = choose_chart(COUNTRIES, "bar", "country", "revenue", "Revenue")
    assert (spec.kind, spec.x, spec.y, spec.color) == ("bar", "country", "revenue", "region")


def test_invalid_suggestion_falls_back_to_heuristics():
    spec = choose_chart(COUNTRIES, "line", "does_not_exist", "revenue")
    assert (spec.kind, spec.x, spec.y) == ("bar", "country", "revenue")


def test_time_series_heuristic_picks_line():
    df = pd.DataFrame({"month": ["2024-01", "2024-02", "2024-03"], "orders": [5, 7, 6]})
    assert choose_chart(df).kind == "line"


def test_pie_with_too_many_slices_becomes_bar():
    df = pd.DataFrame({"name": [f"p{i}" for i in range(20)], "value": range(20)})
    assert choose_chart(df, "pie", "name", "value").kind == "bar"


def test_scatter_requires_numeric_axes():
    df = pd.DataFrame({"product": ["a", "b", "c"], "price": [1.0, 2.0, 3.0], "units": [30, 20, 10]})
    spec = choose_chart(df, "scatter", "price", "units")
    assert spec.kind == "scatter" and spec.hover == "product"
    assert choose_chart(df, "scatter", "product", "units").kind == "bar"


def test_table_only_and_empty_results_have_no_figure():
    assert choose_chart(COUNTRIES, "table_only").kind == "table_only"
    assert choose_chart(pd.DataFrame({"a": []}), "bar", "a", "a").kind == "table_only"
    assert build_figure(choose_chart(COUNTRIES, "table_only"), COUNTRIES) is None


@pytest.mark.parametrize("kind", ["bar", "line", "pie", "scatter"])
def test_figures_are_built(kind):
    df = pd.DataFrame({"x": [1, 2, 3], "label": ["a", "b", "c"], "y": [3.0, 1.0, 2.0]})
    x = "x" if kind in ("scatter", "line") else "label"
    figure = build_figure(choose_chart(df, kind, x, "y", "Title"), df)
    assert figure is not None and figure.layout.title.text == "Title"


def test_line_chart_is_sorted_by_x():
    df = pd.DataFrame({"month": ["2024-03", "2024-01", "2024-02"], "orders": [3, 1, 2]})
    figure = build_figure(choose_chart(df, "line", "month", "orders"), df)
    assert list(figure.data[0].x) == ["2024-01", "2024-02", "2024-03"]


def test_helpers():
    assert pretty_label("avg_order_value") == "Avg order value"
    assert is_temporal(pd.Series(["2024-01-05", "2024-02-01"], name="d"))
    assert not is_temporal(pd.Series(["red", "blue"], name="colour"))
    assert format_metric(1234567.891) == "1,234,567.89"
    assert format_metric(42) == "42"
    assert format_metric(None) == "-"
