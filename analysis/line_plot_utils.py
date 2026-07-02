import csv
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml


DEFAULT_INPUT_PATH = "results/aggregated/round_metrics.csv"


def load_plot_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open() as f:
        config = yaml.safe_load(f) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Plot config must be a YAML mapping: {config_path}")
    return config


def load_csv_rows(path: str | Path) -> list[dict[str, Any]]:
    csv_path = Path(path)
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        return [{key: coerce_scalar(value) for key, value in row.items()} for row in reader]


def load_csv_rows_from_inputs(inputs: Any, source_column: str = "source") -> list[dict[str, Any]]:
    rows = []
    for spec in normalize_input_specs(inputs):
        input_rows = load_csv_rows(spec["path"])
        label = spec.get("label")
        metadata = spec.get("metadata", {})
        for row in input_rows:
            row = dict(row)
            if label is not None:
                row[source_column] = label
            row.update(metadata)
            rows.append(row)
    return rows


def normalize_input_specs(inputs: Any) -> list[dict[str, Any]]:
    if inputs is None:
        inputs = DEFAULT_INPUT_PATH
    if isinstance(inputs, (str, Path)):
        return [{"path": inputs}]
    if not isinstance(inputs, list):
        raise ValueError("input_path/input_paths must be a path string, a list of paths, or a list of mappings.")

    specs = []
    for item in inputs:
        if isinstance(item, (str, Path)):
            path = Path(item)
            specs.append({"path": item, "label": path.parent.name or path.stem})
            continue
        if isinstance(item, dict):
            if "path" not in item:
                raise ValueError("Each input mapping must include a path field.")
            spec = dict(item)
            spec.setdefault("metadata", {})
            specs.append(spec)
            continue
        raise ValueError("Each input item must be a path string or a mapping.")
    return specs


def coerce_scalar(value: Any) -> Any:
    if value is None:
        return None
    if not isinstance(value, str):
        return value

    stripped = value.strip()
    if stripped == "" or stripped.lower() in {"none", "null", "nan"}:
        return None

    try:
        integer = int(stripped)
    except ValueError:
        integer = None
    if integer is not None and stripped == str(integer):
        return integer

    try:
        return float(stripped)
    except ValueError:
        return stripped


def normalize_columns(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def apply_filters(rows: list[dict[str, Any]], filters: Any) -> list[dict[str, Any]]:
    if not filters:
        return rows
    rules = normalize_filters(filters)
    return [row for row in rows if row_matches_filters(row, rules)]


def normalize_filters(filters: Any) -> list[dict[str, Any]]:
    if isinstance(filters, dict):
        return [
            {"column": column, "op": "in" if isinstance(value, list) else "eq", "value": value}
            for column, value in filters.items()
        ]
    if isinstance(filters, list):
        return filters
    raise ValueError("filters must be a mapping or a list of filter rules.")


def row_matches_filters(row: dict[str, Any], rules: list[dict[str, Any]]) -> bool:
    return all(row_matches_filter(row, rule) for rule in rules)


def row_matches_filter(row: dict[str, Any], rule: dict[str, Any]) -> bool:
    column = rule["column"]
    op = rule.get("op", "eq")
    expected = rule.get("value")
    actual = row.get(column)

    if op == "eq":
        return actual == coerce_scalar(expected)
    if op == "ne":
        return actual != coerce_scalar(expected)
    if op == "in":
        return actual in {coerce_scalar(value) for value in expected}
    if op == "not_in":
        return actual not in {coerce_scalar(value) for value in expected}
    if op == "gt":
        return actual > coerce_scalar(expected)
    if op == "gte":
        return actual >= coerce_scalar(expected)
    if op == "lt":
        return actual < coerce_scalar(expected)
    if op == "lte":
        return actual <= coerce_scalar(expected)
    if op == "contains":
        return str(expected) in str(actual)
    raise ValueError(f"Unsupported filter op: {op}")


def aggregate_rows(
    rows: list[dict[str, Any]],
    *,
    x_column: str,
    y_column: str,
    compare_by: list[str],
    aggregation: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if not aggregation:
        return rows

    method = aggregation.get("method", "mean")
    group_by = aggregation.get("group_by") or [x_column, *compare_by]
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row.get(column) for column in group_by)
        groups[key].append(row)

    aggregated = []
    for key, group_rows in groups.items():
        values = [row[y_column] for row in group_rows if row.get(y_column) is not None]
        if not values:
            continue

        row = {column: value for column, value in zip(group_by, key)}
        row[y_column] = aggregate_values(values, method)
        row["num_points"] = len(values)
        aggregated.append(row)
    return aggregated


def aggregate_values(values: list[Any], method: str) -> Any:
    if method == "mean":
        return sum(values) / len(values)
    if method == "median":
        return statistics.median(values)
    if method == "min":
        return min(values)
    if method == "max":
        return max(values)
    if method == "sum":
        return sum(values)
    if method == "count":
        return len(values)
    if method == "first":
        return values[0]
    if method == "last":
        return values[-1]
    raise ValueError(f"Unsupported aggregation method: {method}")


def build_line_series(
    rows: list[dict[str, Any]],
    *,
    x_column: str,
    y_column: str,
    compare_by: list[str],
) -> dict[str, list[tuple[Any, float]]]:
    series = defaultdict(list)
    for row in rows:
        if x_column not in row or y_column not in row:
            continue
        if row[x_column] is None or row[y_column] is None:
            continue
        label = build_series_label(row, compare_by)
        series[label].append((row[x_column], float(row[y_column])))

    return {
        label: sorted(points, key=lambda item: sort_key(item[0]))
        for label, points in sorted(series.items())
    }


def build_series_label(row: dict[str, Any], compare_by: list[str]) -> str:
    if not compare_by:
        return "value"
    return ", ".join(f"{column}={row.get(column)}" for column in compare_by)


def sort_key(value: Any) -> tuple[int, Any]:
    if isinstance(value, (int, float)):
        return (0, value)
    return (1, str(value))


def require_columns(rows: list[dict[str, Any]], columns: list[str]):
    available = set().union(*(row.keys() for row in rows)) if rows else set()
    missing = [column for column in columns if column not in available]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")
