"""Permutation significance for the broad 200-split unevenness correlations."""

from __future__ import annotations

import csv
import math
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

from swimresearch.analysis.analyze_200_evenness import METRICS, split_cv
from swimresearch.analysis.analyze_200_evenness_broad import analysis_cells, official_meets, remote_meets
from swimresearch.analysis.analyze_illinois_pacing import OUT


REPETITIONS = 10000
WITHIN_MEET_REPETITIONS = 5000
FIELDS = [
    "course", "stroke", "metric", "eligible_cells", "eligible_swimmer_events",
    "rank_correlation", "permutation_p_two_sided", "holm_p_16_tests",
    "leave_one_year_out_min", "leave_one_year_out_max", "years",
]
WITHIN_FIELDS = [
    "course", "stroke", "metric", "eligible_meets", "eligible_cells",
    "eligible_swimmer_events", "positive_meets", "rank_correlation", "permutation_p_two_sided",
    "holm_p_16_tests",
]


def centered_ranks(cells: list[list[dict]], metric: str) -> list[tuple[np.ndarray, np.ndarray]]:
    output = []
    for cell in cells:
        count = len(cell)
        time = (rankdata([row["time"] for row in cell]) - 0.5) / count - 0.5
        cv = (rankdata([split_cv(row, metric) for row in cell]) - 0.5) / count - 0.5
        output.append((time, cv))
    return output


def correlation_from_ranks(ranked: list[tuple[np.ndarray, np.ndarray]]) -> float:
    numerator = sum(float(np.dot(x, y)) for x, y in ranked)
    x2 = sum(float(np.dot(x, x)) for x, _ in ranked)
    y2 = sum(float(np.dot(y, y)) for _, y in ranked)
    return numerator / math.sqrt(x2 * y2)


def permutation_p(ranked: list[tuple[np.ndarray, np.ndarray]], seed: int,
                  repetitions: int = REPETITIONS, batch_size: int = 256) -> float:
    """Shuffle unevenness ranks inside each exact matched cell; two-sided p."""
    rng = np.random.default_rng(seed)
    observed = correlation_from_ranks(ranked)
    denominator = math.sqrt(
        sum(float(np.dot(x, x)) for x, _ in ranked)
        * sum(float(np.dot(y, y)) for _, y in ranked)
    )
    extreme = 0
    for start in range(0, repetitions, batch_size):
        batch = min(batch_size, repetitions - start)
        null_numerators = np.zeros(batch)
        for x, y in ranked:
            # Independent random order in each row gives a uniform permutation.
            order = np.argsort(rng.random((batch, len(y))), axis=1)
            null_numerators += y[order] @ x
        extreme += int(np.count_nonzero(np.abs(null_numerators / denominator) >= abs(observed)))
    return (extreme + 1) / (repetitions + 1)


def holm_adjust(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def matched_cells_by_event(meets: dict[str, list[dict]]) -> dict[tuple[str, str], list[list[dict]]]:
    grouped: dict[tuple[str, str], list[list[dict]]] = defaultdict(list)
    for cell in analysis_cells(meets, "season_class"):
        grouped[(cell[0]["course"], cell[0]["stroke"])].append(cell)
    return grouped


def within_meet_cells_by_event(meets: dict[str, list[dict]], minimum: int = 8) -> dict[tuple[str, str], list[list[dict]]]:
    grouped: dict[tuple[str, str], list[list[dict]]] = defaultdict(list)
    for rows in meets.values():
        by_peer: dict[tuple, list[dict]] = defaultdict(list)
        for row in rows:
            by_peer[(row["course"], row["stroke"], row["sex"], row["age"])].append(row)
        for (course, stroke, _sex, _age), cell in by_peer.items():
            if len(cell) >= minimum:
                grouped[(course, stroke)].append(cell)
    return grouped


def leave_one_year_out(meets: dict[str, list[dict]], course: str, stroke: str,
                       metric: str) -> tuple[float, float, int]:
    years = {row["year"] for rows in meets.values() for row in rows if row["course"] == course and row["stroke"] == stroke}
    values = []
    for year in sorted(years):
        remaining = {
            meet_id: kept
            for meet_id, rows in meets.items()
            if (kept := [row for row in rows if not (row["year"] == year and row["course"] == course)])
        }
        cells = matched_cells_by_event(remaining).get((course, stroke), [])
        if cells:
            values.append(correlation_from_ranks(centered_ranks(cells, metric)))
    return (min(values), max(values), len(years)) if values else (math.nan, math.nan, len(years))


def summarize(meets: dict[str, list[dict]], repetitions: int = REPETITIONS) -> list[dict]:
    grouped = matched_cells_by_event(meets)
    rows = []
    for course in ("Y", "L"):
        for stroke in ("free", "back", "breast", "fly"):
            cells = grouped.get((course, stroke), [])
            if not cells:
                continue
            for metric_index, metric in enumerate(METRICS):
                ranked = centered_ranks(cells, metric)
                coefficient = correlation_from_ranks(ranked)
                low, high, years = leave_one_year_out(meets, course, stroke, metric)
                rows.append({
                    "course": course, "stroke": stroke, "metric": metric,
                    "eligible_cells": len(cells),
                    "eligible_swimmer_events": sum(map(len, cells)),
                    "rank_correlation": round(coefficient, 3),
                    "permutation_p_two_sided": permutation_p(
                        ranked, seed=20260927 + len(cells) + sum(map(len, cells)) + metric_index,
                        repetitions=repetitions,
                    ),
                    "leave_one_year_out_min": round(low, 3),
                    "leave_one_year_out_max": round(high, 3),
                    "years": years,
                })
    adjusted = holm_adjust([row["permutation_p_two_sided"] for row in rows])
    for row, value in zip(rows, adjusted):
        row["holm_p_16_tests"] = value
    return rows


def summarize_within_meet(meets: dict[str, list[dict]], repetitions: int = WITHIN_MEET_REPETITIONS) -> list[dict]:
    grouped = within_meet_cells_by_event(meets)
    rows = []
    for course in ("Y", "L"):
        for stroke in ("free", "back", "breast", "fly"):
            cells = grouped.get((course, stroke), [])
            if not cells:
                continue
            for metric_index, metric in enumerate(METRICS):
                ranked = centered_ranks(cells, metric)
                by_meet: dict[str, list[list[dict]]] = defaultdict(list)
                for cell in cells:
                    by_meet[cell[0]["meet_id"]].append(cell)
                positive_meets = sum(
                    correlation_from_ranks(centered_ranks(meet_cells, metric)) > 0
                    for meet_cells in by_meet.values()
                )
                rows.append({
                    "course": course, "stroke": stroke, "metric": metric,
                    "eligible_meets": len({row["meet_id"] for cell in cells for row in cell}),
                    "eligible_cells": len(cells),
                    "eligible_swimmer_events": sum(map(len, cells)),
                    "positive_meets": positive_meets,
                    "rank_correlation": round(correlation_from_ranks(ranked), 3),
                    "permutation_p_two_sided": permutation_p(
                        ranked, seed=20261027 + len(cells) + sum(map(len, cells)) + metric_index,
                        repetitions=repetitions,
                    ),
                })
    for row, value in zip(rows, holm_adjust([row["permutation_p_two_sided"] for row in rows])):
        row["holm_p_16_tests"] = value
    return rows


def p_label(value: float, repetitions: int = REPETITIONS) -> str:
    floor = 1 / (repetitions + 1)
    return f"<{2 * floor:.4f}" if value <= floor * 1.000001 else f"{value:.4f}"


def report(rows: list[dict], within_rows: list[dict], repetitions: int = REPETITIONS) -> str:
    lookup = {(row["course"], row["stroke"], row["metric"]): row for row in rows}
    lines = [
        "# Significance of the broad 200-split evenness associations",
        "",
        f"We tested the [broader HY3 analysis](evenness_200_broad.md) by shuffling split-unevenness ranks **within each matched season/meet-class/exact-age/sex/stroke/course cell** {repetitions:,} times, recomputing the pooled within-cell rank correlation each time. The two-sided permutation p-value asks how often a shuffled dataset has an association at least as large in either direction. Holm-adjusted p-values control familywise error across all 16 course × stroke × split-metric tests. The smallest reportable Monte Carlo p is 1/{repetitions + 1:,}; values at that floor should be read as bounds, not exact zeros.",
        "",
        "A positive coefficient means slower swimmers tended to have more uneven splits. 'Last three' excludes the start-affected first 50. Leave-one-year-out ranges recompute the coefficient after omitting each available year; they are robustness checks, **not confidence intervals**.",
        "",
        "| Course | Stroke | Eligible swimmer-events | All four r | Permutation p | Holm p (16 tests) | Last three r | Permutation p | Holm p (16 tests) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for course in ("Y", "L"):
        for stroke in ("free", "back", "breast", "fly"):
            four = lookup.get((course, stroke, "all_four"))
            late = lookup.get((course, stroke, "last_three"))
            if four and late:
                lines.append(
                    f"| {course} | {stroke} | {four['eligible_swimmer_events']:,} | "
                    f"{four['rank_correlation']:+.3f} | {p_label(four['permutation_p_two_sided'], repetitions)} | "
                    f"{p_label(four['holm_p_16_tests'], repetitions)} | "
                    f"{late['rank_correlation']:+.3f} | {p_label(late['permutation_p_two_sided'], repetitions)} | "
                    f"{p_label(late['holm_p_16_tests'], repetitions)} |"
                )
    lines.extend([
        "",
        "## Within-meet permutation check",
        "",
        f"To control differences between meets, we repeated the test within each **single meet, exact age, sex, and stroke**, using cells with at least 8 swimmers and {WITHIN_MEET_REPETITIONS:,} within-cell shuffles. Smaller cells retain more regional swimmers but are noisier. Holm correction again covers the 16 course × stroke × split-metric tests. This is a sensitivity analysis, not an independent replication.",
        "",
        "| Course | Stroke | Swimmer-events | All four r | Holm p | Positive meets | Last three r | Holm p |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    within_lookup = {(row["course"], row["stroke"], row["metric"]): row for row in within_rows}
    for course in ("Y", "L"):
        for stroke in ("free", "back", "breast", "fly"):
            four = within_lookup.get((course, stroke, "all_four"))
            late = within_lookup.get((course, stroke, "last_three"))
            if four and late:
                lines.append(
                    f"| {course} | {stroke} | {four['eligible_swimmer_events']:,} | "
                    f"{four['rank_correlation']:+.3f} | "
                    f"{p_label(four['holm_p_16_tests'], WITHIN_MEET_REPETITIONS)} | "
                    f"{four['positive_meets']}/{four['eligible_meets']} | "
                    f"{late['rank_correlation']:+.3f} | "
                    f"{p_label(late['holm_p_16_tests'], WITHIN_MEET_REPETITIONS)} |"
                )
    lines.extend([
        "",
        "## Leave-one-year-out stability",
        "",
        "| Course | Stroke | Years | All-four r range | Last-three r range |",
        "|---|---|---:|---:|---:|",
    ])
    for course in ("Y", "L"):
        for stroke in ("free", "back", "breast", "fly"):
            four = lookup.get((course, stroke, "all_four"))
            late = lookup.get((course, stroke, "last_three"))
            if four and late:
                lines.append(
                    f"| {course} | {stroke} | {four['years']} | "
                    f"{four['leave_one_year_out_min']:+.3f} to {four['leave_one_year_out_max']:+.3f} | "
                    f"{late['leave_one_year_out_min']:+.3f} to {late['leave_one_year_out_max']:+.3f} |"
                )
    lines.extend([
        "",
        "**Interpretation limit:** These are conditional within-cell permutation p-values. Some swimmers recur across meets or years, and the copied HY3 files use meet-local IDs, so the shuffling cannot preserve every swimmer's longitudinal dependence. P-values may therefore be optimistic for population-wide generalization. Meet/year sensitivity and the separate within-meet analysis matter. Statistical significance does not establish that deliberately equalizing splits causes faster times, nor that pool turns cause the yard–meter coefficient differences.",
        "",
        "The [season/class significance table](evenness_200_significance.csv) and [within-meet significance table](evenness_200_within_meet_significance.csv) contain exact Monte Carlo estimates.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    official, names = official_meets()
    remote, _ = remote_meets(names)
    meets = {**official, **remote}
    rows = summarize(meets)
    within_rows = summarize_within_meet(meets)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "evenness_200_significance.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with (OUT / "evenness_200_within_meet_significance.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=WITHIN_FIELDS)
        writer.writeheader()
        writer.writerows(within_rows)
    (OUT / "evenness_200_significance.md").write_text(report(rows, within_rows))
    print(f"Permutation-tested {len(rows)} broad and {len(within_rows)} within-meet correlations")


if __name__ == "__main__":
    main()
