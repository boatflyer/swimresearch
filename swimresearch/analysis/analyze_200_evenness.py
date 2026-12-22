"""Compare within-race 50-split unevenness in fast and middle-time 200 swims."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from functools import lru_cache

import numpy as np

from swimresearch.analysis.analyze_200_split_ratios import MIN_CELL_SWIMMERS, age_cells, selected_200_races
from swimresearch.analysis.analyze_illinois_pacing import OUT, RACES, read_races


METRICS = ("all_four", "last_three")
FIELDS = ["sample", "course", "stroke", "sex", "eligible_cells", "eligible_swimmers", "fast_swimmers"] + [
    name
    for metric in METRICS
    for name in (
        f"{metric}_fast_median_cv_pct", f"{metric}_middle_median_cv_pct",
        f"{metric}_matched_difference_points", f"{metric}_ci_low", f"{metric}_ci_high",
        f"{metric}_fast_below_middle_pct",
    )
]


@lru_cache(maxsize=20000)
def _split_cv(quarters: tuple[float, ...], metric: str) -> float:
    if metric == "last_three":
        quarters = quarters[1:]
    elif metric != "all_four":
        raise ValueError(metric)
    mean = math.fsum(quarters) / len(quarters)
    return 100 * math.sqrt(math.fsum((value - mean) ** 2 for value in quarters) / len(quarters)) / mean


def split_cv(row: dict, metric: str) -> float:
    """Population standard deviation / mean, as percent; lower is more even."""
    return _split_cv(tuple(row["quarters"]), metric)


def cell_comparison(rows: list[dict], metric: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use the same time-ranked groups as the four-split-ratio analysis."""
    ordered = sorted(rows, key=lambda row: (row["time"], row["swimmer_id"]))
    count = len(ordered)
    fast = np.array([split_cv(row, metric) for row in ordered[:count // 4]])
    middle = np.array([split_cv(row, metric) for row in ordered[count // 3:math.ceil(2 * count / 3)]])
    return fast, middle, fast - np.median(middle)


def bootstrap_difference(cells: list[list[dict]], metric: str, seed: int, repetitions: int = 1000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    estimates = np.empty(repetitions)
    for repetition in range(repetitions):
        differences = []
        for cell in cells:
            draw = [cell[index] for index in rng.integers(0, len(cell), len(cell))]
            differences.extend(cell_comparison(draw, metric)[2])
        estimates[repetition] = np.median(differences)
    return tuple(float(value) for value in np.quantile(estimates, (0.025, 0.975)))


def summarize(sample: str, cells: dict[tuple, list[dict]]) -> list[dict]:
    grouped: dict[tuple, list[list[dict]]] = defaultdict(list)
    for (course, stroke, sex, _age), cell in sorted(cells.items()):
        grouped[(course, stroke, sex)].append(cell)
        grouped[(course, stroke, "All")].append(cell)
    summary = []
    for (course, stroke, sex), group in sorted(grouped.items()):
        result = {
            "sample": sample, "course": course, "stroke": stroke, "sex": sex,
            "eligible_cells": len(group), "eligible_swimmers": sum(map(len, group)),
            "fast_swimmers": sum(len(cell) // 4 for cell in group),
        }
        for metric in METRICS:
            comparisons = [cell_comparison(cell, metric) for cell in group]
            fast = np.concatenate([item[0] for item in comparisons])
            middle = np.concatenate([item[1] for item in comparisons])
            differences = np.concatenate([item[2] for item in comparisons])
            low, high = bootstrap_difference(group, metric, seed=20260926 + len(fast) + len(group))
            result.update({
                f"{metric}_fast_median_cv_pct": round(float(np.median(fast)), 2),
                f"{metric}_middle_median_cv_pct": round(float(np.median(middle)), 2),
                f"{metric}_matched_difference_points": round(float(np.median(differences)), 2),
                f"{metric}_ci_low": round(low, 2),
                f"{metric}_ci_high": round(high, 2),
                f"{metric}_fast_below_middle_pct": round(float(100 * np.mean(differences < 0)), 1),
            })
        summary.append(result)
    return summary


def report(summary: list[dict], samples: dict[str, int]) -> str:
    lookup = {(row["sample"], row["stroke"], row["sex"]): row for row in summary}
    lines = [
        "# How uneven are the 50 splits in fast 200 swims?",
        "",
        "Using the validated 2026 Illinois Swimming championship results, we calculate each race's **coefficient of variation (CV)**: standard deviation of its 50-split times divided by their mean, expressed as a percent. A lower CV means more equal 50 times. We calculate it for all four splits and separately for splits 2–4, because the first 50 benefits from the start. The measure describes evenness, **not** optimal pacing. No seed times are used.",
        "",
        f"The primary 200-meter sample uses prelims only ({samples['LCM prelim']:,} valid swimmer-events); 200-yard results use one selected race per swimmer-event ({samples['SCY single-race']:,}). Within course, stroke, meet sex, and exact age, cells with at least {MIN_CELL_SWIMMERS} swimmers are ranked by total time. We compare the fastest quarter with the middle third. The matched difference is the median fast swimmer's CV minus the middle-time median CV in their exact matched cell, so a negative value means more even splits. It need not equal the difference of the two pooled medians shown.",
        "",
        "| Course | Stroke | Fast n | Four splits: fast / middle CV | Matched difference (95% CI) | Splits 2–4: fast / middle CV | Matched difference (95% CI) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for sample in ("LCM prelim", "SCY single-race"):
        for stroke in ("free", "back", "breast", "fly"):
            row = lookup.get((sample, stroke, "All"))
            if row is None:
                continue
            lines.append(
                f"| {sample} | {stroke} | {row['fast_swimmers']} | "
                f"{row['all_four_fast_median_cv_pct']:.2f}% / {row['all_four_middle_median_cv_pct']:.2f}% | "
                f"{row['all_four_matched_difference_points']:+.2f} pp ({row['all_four_ci_low']:+.2f} to {row['all_four_ci_high']:+.2f}) | "
                f"{row['last_three_fast_median_cv_pct']:.2f}% / {row['last_three_middle_median_cv_pct']:.2f}% | "
                f"{row['last_three_matched_difference_points']:+.2f} pp ({row['last_three_ci_low']:+.2f} to {row['last_three_ci_high']:+.2f}) |"
            )
    lines.extend([
        "",
        "## Finals/opportunity sensitivity for 200 meters",
        "",
        "For the same prelim swimmers, we also take their fastest available race (possibly a final). The expanded cohort includes everyone with a valid race. The table shows matched CV differences in percentage points; negative means faster swimmers were more even. A sign that changes with race selection is not a robust finding.",
        "",
        "| Stroke | Prelim only: all 4 / last 3 | Best race, same swimmers | Best race, expanded cohort |",
        "|---|---:|---:|---:|",
    ])
    for stroke in ("free", "back", "breast", "fly"):
        rows = [lookup.get((sample, stroke, "All")) for sample in ("LCM prelim", "LCM best, prelim cohort", "LCM all-best")]
        if all(rows):
            cells = [f"{row['all_four_matched_difference_points']:+.2f} / {row['last_three_matched_difference_points']:+.2f}" for row in rows]
            lines.append(f"| {stroke} | {cells[0]} | {cells[1]} | {cells[2]} |")
    meter_free = lookup[("LCM prelim", "free", "All")]
    meter_fly = lookup[("LCM prelim", "fly", "All")]
    yard_free = lookup[("SCY single-race", "free", "All")]
    yard_fly = lookup[("SCY single-race", "fly", "All")]
    best_free = lookup[("LCM best, prelim cohort", "free", "All")]
    lines.extend([
        "",
        "## What can we conclude?",
        "",
        f"In these 200-meter prelims, faster freestyle and butterfly swimmers had more equal **four-split** times: matched CV differences of {meter_free['all_four_matched_difference_points']:+.2f} and {meter_fly['all_four_matched_difference_points']:+.2f} percentage points. Their unadjusted bootstrap intervals exclude zero, but these are two findings among several exploratory comparisons. The butterfly fast group has only {meter_fly['fast_swimmers']} swimmers.",
        "",
        f"The evidence is weaker when we remove the start-affected first 50: the matched differences are {meter_free['last_three_matched_difference_points']:+.2f} points for freestyle and {meter_fly['last_three_matched_difference_points']:+.2f} for butterfly, with both intervals spanning zero. Freestyle's four-split difference also shrinks to {best_free['all_four_matched_difference_points']:+.2f} points when the same swimmers' fastest available race replaces their prelim. The first 50 and race-selection opportunity may therefore matter to the interpretation.",
        "",
        f"There is no convincing cross-course rule: the 200-yard four-split differences are {yard_free['all_four_matched_difference_points']:+.2f} points for freestyle and {yard_fly['all_four_matched_difference_points']:+.2f} for butterfly, with intervals spanning zero. We can say that some faster 200-meter prelim swims were more even in this sample—not that deliberately equalizing splits will make swimmers faster.",
    ])
    lines.extend([
        "",
        "The [aggregate table](evenness_200_summary.csv) includes sex-specific counts and the share of fast swimmers below their matched middle-time CV. Intervals bootstrap within exact-age/sex/stroke cells, reranking swimmers on each draw. These are descriptive associations in one championship series; they cannot show that deliberately changing pacing would make a swimmer faster. Pool length and turns differ, so yards and meters remain separate. Multiple stroke/metric comparisons are exploratory.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    races = read_races(RACES)
    prelim = selected_200_races(races, "LCM prelim")
    all_best = selected_200_races(races, "LCM all-best")
    prelim_keys = {(row["swimmer_id"], row["course"], row["stroke"]) for row in prelim}
    samples = {
        "LCM prelim": prelim,
        "LCM best, prelim cohort": [row for row in all_best if (row["swimmer_id"], row["course"], row["stroke"]) in prelim_keys],
        "LCM all-best": all_best,
        "SCY single-race": selected_200_races(races, "SCY single-race"),
    }
    summary = [item for sample, rows in samples.items() for item in summarize(sample, age_cells(rows))]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "evenness_200_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    (OUT / "evenness_200.md").write_text(report(summary, {key: len(rows) for key, rows in samples.items()}))
    print(f"Analyzed {len(prelim):,} 200-meter prelim and {len(samples['SCY single-race']):,} 200-yard swimmer-events")


if __name__ == "__main__":
    main()
