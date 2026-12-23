#!/usr/bin/env python3
"""Draw the charts declared in the product envelopes as static SVG figures for a paper.

Run from the study root:

    uv run --no-project --with matplotlib==3.10.8 python tools/draw_charts.py

For every product with an envelope (or the products named on the command line) it reads the `charts` declared in products/P-0JJ/product.json and the cells in
products/P-0JJ/data.csv, and writes products/P-0JJ/<chart-id>.svg. Nothing is computed here: every point, band and
reference line is a recorded cell or a value copied from the declaration. The viewer still draws the same
declarations with Chart.js; these files are the fixed figures a typeset paper uses.

The envelope lists each file as an output with role `chart`; after drawing, run `paperflow seal P-0JJ` so its hash
is recorded. The SVG files carry no date and a fixed hash salt, so the same cells give the same bytes.
"""
import csv
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
import math  # noqa: E402

from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PRODUCTS = sorted(p.name for p in (ROOT / "products").glob("P-*") if (p / "product.json").exists())

plt.rcParams.update(
    {
        "svg.hashsalt": "paperflow",
        "svg.fonttype": "path",
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#dddddd",
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.5,
    }
)
# A zoomed inset for a chart whose deciding range is flattened by larger values elsewhere: (x0, x1, y0, y1).
# It shows the same cells again at a larger scale; it adds nothing.
INSETS = {("P-001", "wer-rel-by-speed"): (0.97, 1.53, -0.02, 0.26)}
# Okabe-Ito, distinguishable with the common forms of colour blindness.
COLOURS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
REFERENCE = "#555555"


def number(value):
    return None if value in ("", None) else float(value)


def formatter(column):
    """Tick labels in the column's own format: a ratio with a percent format is shown as a percentage."""
    fmt = (column or {}).get("format") or ""
    return fmt.endswith("%")


def percent(axis):
    """Percent tick labels with as many decimals as the tick step needs (0.5% steps get one, 10% steps none)."""
    ticks = axis.get_majorticklocs()
    step = abs(ticks[1] - ticks[0]) * 100 if len(ticks) > 1 else 1
    decimals = max(0, -math.floor(math.log10(step) + 1e-9)) if step > 0 else 0
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:.{decimals}f}%"))


def label(spec, columns, axis_spec=None):
    if axis_spec and axis_spec.get("label"):
        return axis_spec["label"]
    if spec.get("label"):
        return spec["label"]
    column = columns.get(spec["column"], {})
    text = column.get("label") or spec["column"].replace("_", " ")
    return f"{text} ({column['unit']})" if column.get("unit") and column.get("unit") != "ratio" else text


def wrap(text):
    return "\n".join(textwrap.wrap(text, 34)) if text else text


def side(chart, rows, value):
    """The end of the x axis (0 left, 1 right) where the data is farther from a reference value, for its label."""
    x = chart["x"]["column"]
    if chart["x"].get("scale") == "category":
        return 1
    known = [r for r in rows if number(r[x]) is not None]
    ends = [min(number(r[x]) for r in known), max(number(r[x]) for r in known)]
    gap = []
    for end in ends:
        values = [number(r[c]) for r in known if number(r[x]) == end for y in chart["y"] for c in (y["column"], y.get("low"), y.get("high")) if c and number(r.get(c, "")) is not None]
        gap.append(min((abs(v - value) for v in values), default=0))
    return 0 if gap[0] > gap[1] else 1


def references(ax, chart, rows=(), labels=True):
    box = {"boxstyle": "square,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.85}
    for ref in chart.get("references", []):
        draw = ax.axhline if ref["axis"] == "y" else ax.axvline
        draw(ref["value"], color=REFERENCE, linestyle="--", linewidth=1, zorder=1)
        if not labels:
            continue
        if ref["axis"] == "y":
            at = side(chart, rows, ref["value"]) if rows else 1
            ax.annotate(ref["label"], xy=(at, ref["value"]), xycoords=("axes fraction", "data"), xytext=(-2 if at else 2, 3), textcoords="offset points", ha="right" if at else "left", va="bottom", fontsize=7, color=REFERENCE, bbox=box, zorder=4)
        else:
            ax.annotate(ref["label"], xy=(ref["value"], 1), xycoords=("data", "axes fraction"), xytext=(-3, -2), textcoords="offset points", ha="right", va="top", fontsize=7, color=REFERENCE, rotation=90, bbox=box, zorder=4)


def groups(rows, chart):
    """Rows split by the `series` column, in the order they first appear; one group when there is none."""
    series = chart.get("series")
    if not series:
        return [(None, rows)]
    out = {}
    for row in rows:
        out.setdefault(row[series], []).append(row)
    return list(out.items())


def line(ax, chart, rows, columns):
    x = chart["x"]["column"]
    lines = [(name, y, part) for name, part in groups(rows, chart) for y in chart["y"]]
    for i, (name, y, part) in enumerate(lines):
        points = [(number(r[x]), number(r[y["column"]]), number(r.get(y.get("low"), "")), number(r.get(y.get("high"), ""))) for r in part]
        points = [p for p in points if p[1] is not None]
        colour = COLOURS[i % len(COLOURS)]
        text = f"{name}x" if name is not None and chart.get("series") == "speed" else (name if name is not None else y.get("label"))
        ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", color=colour, label=text, zorder=3)
        if y.get("low") and all(p[2] is not None and p[3] is not None for p in points):
            ax.fill_between([p[0] for p in points], [p[2] for p in points], [p[3] for p in points], color=colour, alpha=0.14 if len(lines) > 1 else 0.2, linewidth=0, zorder=2)
    ax.set_xticks(sorted({number(r[x]) for r in rows if any(number(r[y["column"]]) is not None for y in chart["y"])}))
    if any(text for text in (ax.get_legend_handles_labels()[1])):
        # A chart may put its legend in one row above the plot ("legend": "above") when every corner holds data; otherwise Matplotlib picks the emptiest corner.
        if chart.get("legend") == "above":
            ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(ax.get_legend_handles_labels()[1]))
        else:
            ax.legend(frameon=False)


def scatter(ax, chart, rows, columns, key):
    x = chart["x"]["column"]
    sets = [(name, y, part) for name, part in groups(rows, chart) for y in chart["y"]]
    for i, (name, y, part) in enumerate(sets):
        colour = COLOURS[i % len(COLOURS)]
        if name is not None:
            ax.plot([], [], "o", color=colour, label=name)
        for n, r in enumerate(part):
            vx, vy = number(r[x]), number(r[y["column"]])
            if vx is None or vy is None:
                continue
            low, high = number(r.get(y.get("low"), "")), number(r.get(y.get("high"), ""))
            yerr = [[vy - low], [high - vy]] if low is not None and high is not None else None
            ax.errorbar([vx], [vy], yerr=yerr, fmt="o", color=colour, ecolor=colour, elinewidth=1, capsize=2.5, zorder=3)
            point = chart.get("point_label", key)
            # Labels alternate above and below the point, unless the chart fixes one offset (points), centred on it.
            # The offset may also be a map from "<series>|<label>" to an offset, with "*" for the rest, to move a label off a crowded neighbour.
            offset = chart.get("label_offset")
            if isinstance(offset, dict):
                offset = offset.get(f"{name}|{r[point]}", offset.get("*"))
            ax.annotate(f"{r[point]}x" if point == "speed" else r[point], (vx, vy), xytext=tuple(offset) if offset else (4, 3 if n % 2 == 0 else -9),
                        textcoords="offset points", fontsize=7, va="center" if offset else "baseline", ha="right" if offset and offset[0] < 0 else "left")
    if any(name is not None for name, _, _ in sets):
        ax.legend(frameon=False)


def dumbbell(ax, chart, rows, columns):
    x = chart["x"]["column"]
    cats = [r[x] for r in rows]
    positions = range(len(cats))
    a, b = chart["y"][0]["column"], chart["y"][1]["column"]
    for pos, r in zip(positions, rows):
        ax.plot([pos, pos], [number(r[a]), number(r[b])], color="#999999", linewidth=1.2, zorder=2)
    ax.scatter(list(positions), [number(r[a]) for r in rows], color=COLOURS[0], label=label(chart["y"][0], columns), zorder=3)
    ax.scatter(list(positions), [number(r[b]) for r in rows], color=COLOURS[1], label=label(chart["y"][1], columns), zorder=3)
    ax.set_xticks(list(positions), cats)
    ax.legend(frameon=False)


def draw(product, chart, rows, columns, key):
    fig, ax = plt.subplots(figsize=(4.8, 3.0), layout="constrained")
    kind = chart["type"]
    if kind == "line":
        line(ax, chart, rows, columns)
    elif kind == "scatter":
        scatter(ax, chart, rows, columns, key)
    elif kind == "dumbbell":
        dumbbell(ax, chart, rows, columns)
    else:
        sys.exit(f"{product} {chart['id']}: chart type {kind} is not drawn by this tool")
    references(ax, chart, rows)
    axes = chart.get("axes", {})
    ax.set_xlabel(label(chart["x"], columns, axes.get("x")) if chart["x"].get("scale") != "category" else "")
    ax.set_ylabel(wrap(label(chart["y"][0], columns, axes.get("y")) if len(chart["y"]) == 1 or axes.get("y") else ""))
    if axes.get("y", {}).get("zero"):
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
    if chart["x"].get("scale") != "category" and formatter(columns.get(chart["x"]["column"])):
        percent(ax.xaxis)
    if formatter(columns.get(chart["y"][0]["column"])):
        percent(ax.yaxis)
    if zoom := INSETS.get((product, chart["id"])):
        inset = ax.inset_axes((0.1, 0.44, 0.4, 0.48), xlim=zoom[:2], ylim=zoom[2:])
        line(inset, chart, rows, columns)
        references(inset, chart, labels=False)
        ticks = [number(r[chart["x"]["column"]]) for r in rows if zoom[0] <= number(r[chart["x"]["column"]]) <= zoom[1]]
        inset.set_xticks(ticks, [f"{t:g}" for t in ticks])
        inset.tick_params(labelsize=6.5)
        inset.set_xlabel("")
        inset.set_title("1.0x to 1.5x enlarged", fontsize=7)
        percent(inset.yaxis)
        inset.set_facecolor("white")
        marks = ax.indicate_inset_zoom(inset, edgecolor="#888888")
        for connector in marks.connectors:
            connector.set_visible(False)
    out = ROOT / "products" / product / f"{chart['id']}.svg"
    fig.savefig(out, format="svg", metadata={"Date": None})
    plt.close(fig)
    return out


def main():
    for product in sys.argv[1:] or PRODUCTS:
        envelope = json.loads((ROOT / "products" / product / "product.json").read_text(encoding="utf-8"))
        with open(ROOT / "products" / product / "data.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        columns = {c["name"]: c for c in envelope["columns"]}
        for chart in envelope.get("charts", []):
            # `where` keeps only the rows whose columns hold the given value, or one of a list of values.
            part = [r for r in rows if all(r[k] in (v if isinstance(v, list) else [v]) for k, v in chart.get("where", {}).items())]
            print(draw(product, chart, part, columns, envelope["key"][0]).relative_to(ROOT))


if __name__ == "__main__":
    main()
