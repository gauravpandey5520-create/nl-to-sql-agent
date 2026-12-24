"""Choose and build a chart for a query result.

The LLM suggests a chart type and axes, but it has not seen the data, so every suggestion is checked
against the real result (columns exist, y is numeric, pie slices are few, ...) and replaced by a
heuristic choice when it does not fit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype

from .prompts import CHART_TYPES

_TEMPORAL_NAME = re.compile(r"(^|_)(date|day|week|month|quarter|year|period|time)(_|$)", re.IGNORECASE)
_TEMPORAL_VALUE = re.compile(r"^\d{4}(-(0[1-9]|1[0-2]|Q[1-4]|W\d{2})(-\d{2})?)?([ T].*)?$")
MAX_PIE_SLICES = 12
MAX_CATEGORY_BARS = 60


@dataclass(frozen=True)
class ChartSpec:
    kind: str  # bar | line | pie | scatter | metric | table_only
    x: str | None = None
    y: str | None = None
    title: str = ""
    color: str | None = None
    hover: str | None = None


def pretty_label(column: str) -> str:
    text = re.sub(r"[_\s]+", " ", str(column)).strip()
    return text[:1].upper() + text[1:] if text else str(column)


def _numeric(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if is_numeric_dtype(df[c]) and not is_bool_dtype(df[c])]


def is_temporal(series: pd.Series) -> bool:
    if is_datetime64_any_dtype(series):
        return True
    if _TEMPORAL_NAME.search(str(series.name)):
        return True
    values = series.dropna().astype(str).head(20)
    return not values.empty and all(_TEMPORAL_VALUE.match(v) for v in values)


def _looks_like_id(column: str) -> bool:
    lowered = column.lower()
    return lowered == "id" or lowered.endswith("_id")


def _extras(df: pd.DataFrame, used: set[str]) -> tuple[str | None, str | None]:
    """Pick a low-cardinality text column to colour by, and a label column for hover text."""
    text_cols = [c for c in df.columns if c not in used and not is_numeric_dtype(df[c])]
    color = next((c for c in text_cols if 2 <= df[c].nunique() <= 10 and df[c].nunique() < len(df)), None)
    hover = next((c for c in text_cols if c != color), None)
    return color, hover


def _heuristic(df: pd.DataFrame, title: str) -> ChartSpec:
    numeric = _numeric(df)
    dims = [c for c in df.columns if c not in numeric]
    measures = [c for c in numeric if not _looks_like_id(c)] or numeric
    if dims and measures and len(df) >= 2:
        x = next((c for c in dims if is_temporal(df[c])), dims[0])
        kind = "line" if is_temporal(df[x]) else "bar"
        if kind == "bar" and df[x].nunique() > MAX_CATEGORY_BARS:
            return ChartSpec("table_only", title=title)
        color, _ = _extras(df, {x, measures[0]})
        return ChartSpec(kind, x=x, y=measures[0], title=title, color=color)
    if len(measures) >= 2 and len(df) >= 3:
        first = measures[0]
        if is_temporal(df[first]):
            return ChartSpec("line", x=first, y=measures[1], title=title)
        color, hover = _extras(df, {measures[0], measures[1]})
        return ChartSpec("scatter", x=measures[0], y=measures[1], title=title, color=color, hover=hover)
    return ChartSpec("table_only", title=title)


def choose_chart(df: pd.DataFrame | None, kind: str = "", x: str = "", y: str = "", title: str = "") -> ChartSpec:
    """Validate the LLM's chart suggestion against the result and fall back to heuristics."""
    if df is None or df.empty:
        return ChartSpec("table_only", title=title)
    if df.shape == (1, 1):
        return ChartSpec("metric", y=str(df.columns[0]), title=title)
    kind = kind if kind in CHART_TYPES else ""
    if kind == "table_only":
        return ChartSpec("table_only", title=title)
    numeric = set(_numeric(df))
    columns = set(df.columns)
    if not kind or x not in columns or y not in numeric or x == y or len(df) < 2:
        return _heuristic(df, title)
    if kind == "scatter" and x not in numeric:
        kind = "bar"
    if kind == "pie" and (len(df) > MAX_PIE_SLICES or (df[y] < 0).any()):
        kind = "bar"
    if kind == "bar" and df[x].nunique() > MAX_CATEGORY_BARS:
        return ChartSpec("table_only", title=title)
    color, hover = _extras(df, {x, y}) if kind in ("bar", "scatter") else (None, None)
    return ChartSpec(kind, x=x, y=y, title=title, color=color, hover=hover)


def build_figure(spec: ChartSpec, df: pd.DataFrame) -> go.Figure | None:
    """Plotly figure for ``spec`` (None for metric/table-only results)."""
    if spec.kind not in ("bar", "line", "pie", "scatter") or spec.x is None or spec.y is None:
        return None
    labels = {c: pretty_label(c) for c in df.columns}
    title = spec.title or None
    if spec.kind == "line":
        fig = px.line(df.sort_values(spec.x), x=spec.x, y=spec.y, color=spec.color, markers=True,
                      labels=labels, title=title)
    elif spec.kind == "pie":
        fig = px.pie(df, names=spec.x, values=spec.y, hole=0.35, labels=labels, title=title)
        fig.update_traces(textposition="inside", textinfo="percent+label")
    elif spec.kind == "scatter":
        fig = px.scatter(df, x=spec.x, y=spec.y, color=spec.color, hover_name=spec.hover, labels=labels,
                         title=title)
        fig.update_traces(marker={"size": 10, "opacity": 0.8})
    else:
        long_labels = df[spec.x].astype(str).str.len().max() > 14 and len(df) <= 25
        if long_labels:
            data = df.iloc[::-1]
            fig = px.bar(data, x=spec.y, y=spec.x, color=spec.color, orientation="h", labels=labels, title=title)
        else:
            fig = px.bar(df, x=spec.x, y=spec.y, color=spec.color, labels=labels, title=title)
        if is_temporal(df[spec.x]) and not long_labels:
            fig.update_xaxes(type="category")
    fig.update_layout(margin={"l": 10, "r": 10, "t": 50 if title else 20, "b": 10}, legend_title_text="")
    return fig


def format_metric(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "-"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.2f}"
    try:
        number = float(value)  # numpy scalars
    except (TypeError, ValueError):
        return str(value)
    return f"{int(number):,}" if number.is_integer() and "int" in type(value).__name__ else f"{number:,.2f}"
