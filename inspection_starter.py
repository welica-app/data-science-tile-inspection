"""Load the supplied split and count binary outcomes for the tile notebook."""
import csv
from datetime import date
from html import escape
from math import exp, isfinite
from pathlib import Path
from statistics import mean, pstdev


CUTOFF = date(2026, 3, 13)
BATCH_NUMBERS = ("kiln_overshoot_c", "glaze_pressure_range_kpa")
TILE_NUMBERS = ("surface_score", "thickness_error_mm", "lab_reject_score", "reference_defect")


def source_rows(path, key, numeric_columns):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    ids = [row[key] for row in rows]
    if not rows or not all(ids) or len(set(ids)) != len(rows):
        raise ValueError(f"Missing or duplicate {key} in {path.name}")
    for row in rows:
        for column in numeric_columns:
            row[column] = float(row[column]) if column == "thickness_error_mm" else int(row[column])
    return rows


def load_split(data_dir="."):
    """Join many tiles to one batch and split by the agreed whole-batch date."""
    folder = Path(data_dir)
    batches = source_rows(folder / "kiln_batches.csv", "batch_id", BATCH_NUMBERS)
    tiles = source_rows(folder / "tile_inspections.csv", "tile_id", TILE_NUMBERS)
    by_batch = {row["batch_id"]: row for row in batches}
    tile_batch_ids = {row["batch_id"] for row in tiles}
    if tile_batch_ids != set(by_batch):
        raise ValueError("Each tile batch ID must match one kiln batch and every kiln batch must have tiles.")

    training, held_back = [], []
    for tile in tiles:
        batch = by_batch[tile["batch_id"]]
        row = {**batch, **tile}
        if date.fromisoformat(batch["batch_date"]) < CUTOFF:
            training.append(row)
        else:
            held_back.append(row)

    train_batches = {row["batch_id"] for row in training}
    held_back_batches = {row["batch_id"] for row in held_back}
    if not train_batches or not held_back_batches or train_batches & held_back_batches:
        raise ValueError("Expected two non-empty splits without shared batch IDs.")
    audit = {
        "batches": len(batches),
        "tiles": len(tiles),
        "training_batches": len(train_batches),
        "training_tiles": len(training),
        "held_back_batches": len(held_back_batches),
        "held_back_tiles": len(held_back),
        "shared_batch_ids": len(train_batches & held_back_batches),
    }
    return training, held_back, audit


def labels(rows):
    """Return the later reference labels, in the original row order."""
    return [row["reference_defect"] for row in rows]


def matrix(rows, columns):
    """Select numeric features in the order supplied by the notebook."""
    return [[row[column] for column in columns] for row in rows]


def confusion_counts(pairs):
    counts = dict(actual_defects=0, missed_defects=0, unnecessary_inspections=0, tiles=0)
    for actual, flag in pairs:
        counts["tiles"] += 1
        counts["actual_defects"] += actual
        counts["missed_defects"] += int(actual == 1 and flag == 0)
        counts["unnecessary_inspections"] += int(actual == 0 and flag == 1)
    return counts


def score_rows(rows, flags):
    """Return raw counts across all tiles and for each finish."""
    if len(rows) != len(flags) or any(flag not in (0, 1) for flag in flags):
        raise ValueError("Provide one flag of 0 or 1 per held-back tile, in row order.")
    data = [(row["finish"], row["reference_defect"], flag) for row, flag in zip(rows, flags)]
    counts = {"all": confusion_counts((actual, flag) for _, actual, flag in data)}
    for group in sorted({group for group, _, _ in data}):
        counts[group] = confusion_counts((actual, flag) for finish, actual, flag in data if finish == group)
    return counts


def show_scores(scores):
    fields = ["tiles", "actual_defects", "missed_defects", "unnecessary_inspections"]
    print(" | ".join(["run", "finish", *fields]))
    for name, slices in scores.items():
        for group, counts in slices.items():
            print(" | ".join([name, group, *(str(counts[field]) for field in fields)]))


def logistic_score(row, coefficients):
    linear = sum(value * coefficient for value, coefficient in zip(row, coefficients))
    return 1 / (1 + exp(-max(-35, min(linear, 35))))


def fit_logistic(training_values, training_labels):
    """Return a predictor using fixed logistic settings and training-only preparation."""
    if not training_values or not training_values[0] or len(training_values) != len(training_labels):
        raise ValueError("Supply non-empty training inputs and one label per row.")
    if set(training_labels) != {0, 1}:
        raise ValueError("The training sample must contain both binary labels.")
    column_count = len(training_values[0])
    if any(len(row) != column_count for row in training_values):
        raise ValueError("Each training row must use the same columns, in the same order.")
    columns = list(zip(*training_values))
    centres = [mean(column) for column in columns]
    scales = [pstdev(column) or 1 for column in columns]

    def prepare(rows):
        if any(len(row) != column_count for row in rows):
            raise ValueError("Prediction must use the same columns as training.")
        return [
            [1.0] + [(value - centre) / scale for value, centre, scale in zip(row, centres, scales)]
            for row in rows
        ]

    prepared = prepare(training_values)
    coefficients = [0.0] * (column_count + 1)
    step = 0.35 / len(prepared)
    for _ in range(600):
        gradients = [0.0] * len(coefficients)
        for row, actual in zip(prepared, training_labels):
            error = logistic_score(row, coefficients) - actual
            for index, value in enumerate(row):
                gradients[index] += error * value
        # Leave the intercept unpenalized. The small fixed penalty is shared by A and B.
        coefficients = [
            weight - step * (gradient + (weight if index else 0.0))
            for index, (weight, gradient) in enumerate(zip(coefficients, gradients))
        ]

    def predict_probabilities(rows):
        return [logistic_score(row, coefficients) for row in prepare(rows)]

    return predict_probabilities


def bar_chart(values, *, title, unit):
    """Return one simple, labelled bar chart for the values the learner chooses."""
    if not values or len(values) > 6 or any(not isfinite(value) or value < 0 for value in values.values()):
        raise ValueError("Choose one to six labels with finite, non-negative values.")
    width, height = 620, 320
    origin_x, floor, plot_width, plot_height = 70, 245, 520, 155
    maximum = max(values.values()) or 1
    spacing = plot_width / len(values)
    bar_width = min(90, spacing * 0.7)

    def label(x, y, text, size=14, anchor="middle"):
        return (
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'fill="#15263a">{escape(str(text))}</text>'
        )

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{escape(title, quote=True)}" '
        'font-family="sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        label(width / 2, 36, title, 20),
        label(origin_x, 65, unit, anchor="start"),
        f'<line x1="{origin_x}" x2="{origin_x + plot_width}" y1="{floor}" y2="{floor}" stroke="#15263a"/>',
        label(origin_x - 12, floor + 5, "0", anchor="end"),
    ]
    for index, (name, number) in enumerate(values.items()):
        centre = origin_x + (index + 0.5) * spacing
        bar_height = number / maximum * plot_height
        svg.append(
            f'<rect x="{centre - bar_width / 2}" y="{floor - bar_height}" '
            f'width="{bar_width}" height="{bar_height}" fill="#245e91"/>'
        )
        svg.append(label(centre, floor - bar_height - 7, f"{number:g}"))
        svg.append(label(centre, floor + 23, name))
    return "".join([*svg, "</svg>"])
