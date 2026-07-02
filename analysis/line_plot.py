import argparse
from pathlib import Path

try:
    from analysis.line_plot_utils import (
        DEFAULT_INPUT_PATH,
        aggregate_rows,
        apply_filters,
        build_line_series,
        load_csv_rows_from_inputs,
        load_plot_config,
        normalize_columns,
        require_columns,
    )
except ModuleNotFoundError:
    from line_plot_utils import (
        DEFAULT_INPUT_PATH,
        aggregate_rows,
        apply_filters,
        build_line_series,
        load_csv_rows_from_inputs,
        load_plot_config,
        normalize_columns,
        require_columns,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Draw a configurable line plot from an experiment CSV.")
    parser.add_argument("--config", required=True, help="Path to a YAML line plot config.")
    parser.add_argument("--input-path", default=None, help="Override input CSV path from config.")
    parser.add_argument("--output-path", default=None, help="Override output image path from config.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_plot_config(args.config)
    if args.input_path:
        config.pop("input_paths", None)
        config["input_path"] = args.input_path
    if args.output_path:
        config["output_path"] = args.output_path
    plot_from_config(config)


def plot_from_config(config: dict):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("matplotlib is required for analysis.line_plot.") from exc

    input_paths = config.get("input_paths", config.get("input_path", DEFAULT_INPUT_PATH))
    output_path = config["output_path"]
    x_column = config["x"]
    y_column = config["y"]
    compare_by = normalize_columns(config.get("compare_by"))
    filters = config.get("filters")
    aggregation = config.get("aggregation")
    plot_config = config.get("plot", {})
    source_column = config.get("source_column", "source")

    rows = load_csv_rows_from_inputs(input_paths, source_column=source_column)
    require_columns(rows, [x_column, y_column, *compare_by])
    rows = apply_filters(rows, filters)
    if not rows:
        raise ValueError("No rows remain after applying filters.")

    rows = aggregate_rows(
        rows,
        x_column=x_column,
        y_column=y_column,
        compare_by=compare_by,
        aggregation=aggregation,
    )
    series = build_line_series(rows, x_column=x_column, y_column=y_column, compare_by=compare_by)
    if not series:
        raise ValueError("No plottable series were produced from the config.")

    figsize = plot_config.get("figsize", [8, 5])
    marker = plot_config.get("marker", "o")
    linewidth = plot_config.get("linewidth", 2)
    grid = plot_config.get("grid", True)

    fig, ax = plt.subplots(figsize=figsize)
    for label, points in series.items():
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        ax.plot(xs, ys, marker=marker, linewidth=linewidth, label=label)

    ax.set_title(plot_config.get("title", "Line Plot"))
    ax.set_xlabel(plot_config.get("xlabel", x_column))
    ax.set_ylabel(plot_config.get("ylabel", y_column))
    if grid:
        ax.grid(True, alpha=0.3)
    if compare_by or plot_config.get("legend", True):
        ax.legend()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=plot_config.get("dpi", 150))
    print(f"SAVED_PLOT={output_path}")


if __name__ == "__main__":
    main()
