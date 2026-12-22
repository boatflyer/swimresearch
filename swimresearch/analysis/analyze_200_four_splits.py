"""Compare the four normalized 50 splits of fast and middle-time 200 swims."""

from __future__ import annotations

import csv
import math
from collections import defaultdict

import numpy as np

from swimresearch.analysis.analyze_200_split_ratios import MIN_CELL_SWIMMERS, age_cells, selected_200_races
from swimresearch.analysis.analyze_illinois_pacing import OUT, RACES, read_races


BASE_FIELDS = ["sample", "course", "stroke", "sex", "eligible_cells", "eligible_swimmers", "fast_swimmers"]
QUARTER_FIELDS = [
    field
    for quarter in range(1, 5)
    for field in (
        f"split_{quarter}_fast_ratio", f"split_{quarter}_middle_ratio",
        f"split_{quarter}_matched_difference_points",
        f"split_{quarter}_difference_ci_low", f"split_{quarter}_difference_ci_high",
    )
]


def normalized_quarters(row: dict) -> np.ndarray:
    """A ratio of 1 is the swimmer's own average 50 time."""
    return np.asarray(row["quarters"], dtype=float) / (row["time"] / 4)


def cell_profiles(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast and middle profiles plus each fast swim's matched differences."""
    ordered = sorted(rows, key=lambda row: (row["time"], row["swimmer_id"]))
    count = len(ordered)
    fast = np.stack([normalized_quarters(row) for row in ordered[:count // 4]])
    middle = np.stack([normalized_quarters(row) for row in ordered[count // 3:math.ceil(2 * count / 3)]])
    return fast, middle, fast - np.median(middle, axis=0)


def bootstrap_differences(cells: list[list[dict]], seed: int, repetitions: int = 800) -> np.ndarray:
    """Resample within age/sex cells, then rerank race times on each draw."""
    rng = np.random.default_rng(seed)
    draws = np.empty((repetitions, 4))
    for repetition in range(repetitions):
        differences = []
        for cell in cells:
            sampled = [cell[index] for index in rng.integers(0, len(cell), len(cell))]
            differences.append(cell_profiles(sampled)[2])
        draws[repetition] = np.median(np.concatenate(differences), axis=0) * 100
    return np.quantile(draws, (0.025, 0.975), axis=0)


def summarize(sample: str, cells: dict[tuple, list[dict]]) -> list[dict]:
    groups: dict[tuple, list[list[dict]]] = defaultdict(list)
    for (course, stroke, sex, _age), cell in sorted(cells.items()):
        groups[(course, stroke, sex)].append(cell)
        groups[(course, stroke, "All")].append(cell)
    summary = []
    for (course, stroke, sex), group in sorted(groups.items()):
        profiles = [cell_profiles(cell) for cell in group]
        fast = np.concatenate([profile[0] for profile in profiles])
        middle = np.concatenate([profile[1] for profile in profiles])
        differences = np.concatenate([profile[2] for profile in profiles])
        intervals = bootstrap_differences(group, seed=20260926 + len(fast) + len(group))
        result = {
            "sample": sample, "course": course, "stroke": stroke, "sex": sex,
            "eligible_cells": len(group), "eligible_swimmers": sum(map(len, group)),
            "fast_swimmers": len(fast),
        }
        for index in range(4):
            prefix = f"split_{index + 1}_"
            result[prefix + "fast_ratio"] = round(float(np.median(fast[:, index])), 4)
            result[prefix + "middle_ratio"] = round(float(np.median(middle[:, index])), 4)
            result[prefix + "matched_difference_points"] = round(float(np.median(differences[:, index]) * 100), 2)
            result[prefix + "difference_ci_low"] = round(float(intervals[0, index]), 2)
            result[prefix + "difference_ci_high"] = round(float(intervals[1, index]), 2)
        summary.append(result)
    return summary


def profile(row: dict, field: str) -> str:
    return " / ".join(f"{row[f'split_{index}_{field}']:.3f}" for index in range(1, 5))


def differences(row: dict) -> str:
    return " / ".join(f"{row[f'split_{index}_matched_difference_points']:+.1f}" for index in range(1, 5))


def report(summary: list[dict], samples: dict[str, int]) -> str:
    lookup = {(row["sample"], row["stroke"], row["sex"]): row for row in summary}
    lines = [
        "# All four 50-split ratios in 200-yard and 200-meter swims",
        "",
        "Source: [Illinois Swimming's 2026 summer championships](https://www.gomotionapp.com/team/ilslsc/page/events/championship-meets). Each race needs four valid cumulative splits whose finish agrees with the official time within 0.05 second. We subtract successive checkpoints to obtain four 50s, using the official time for the final 50. Each displayed ratio is `that 50's time / (200 time / 4)`: **1.000 means the swimmer's own average 50**, below 1 is quicker and above 1 is slower. The four ratios for any one swimmer sum to 4; pooled medians may not. No seed times are used.",
        "",
        f"The primary 200-meter sample is prelims only ({samples['LCM prelim']:,} valid swimmer-events). The 200-yard sample has one recorded race per swimmer-event ({samples['SCY single-race']:,}). Within course, stroke, meet sex, and exact age, cells need at least {MIN_CELL_SWIMMERS} swimmers. The fastest quarter by total time is compared with the middle third by total time. The four 'difference' values are median fast-swimmer deviations from their own matched cell's middle-time median, in percentage points of average-50 pace; they are not calculated by subtracting the two pooled profiles.",
        "",
        "| Course | Stroke | Fast n | Fast split 1 / 2 / 3 / 4 | Middle-time split 1 / 2 / 3 / 4 | Matched difference, points 1 / 2 / 3 / 4 |",
        "|---|---|---:|---|---|---|",
    ]
    for sample in ("LCM prelim", "SCY single-race"):
        for stroke in ("free", "back", "breast", "fly"):
            row = lookup.get((sample, stroke, "All"))
            if row:
                lines.append(f"| {sample} | {stroke} | {row['fast_swimmers']} | {profile(row, 'fast_ratio')} | {profile(row, 'middle_ratio')} | {differences(row)} |")
    lines.extend([
        "",
        "A negative matched difference means fast swimmers spent a smaller share of their race time on that split. Because the four split shares must sum to 4, a lower value somewhere entails a higher value elsewhere; these are pacing-shape differences, not absolute time gains. The first 50 includes the start, and pool course changes the number of turns, so yards and meters stay separate.",
        "",
        "## 200-meter finals sensitivity",
        "",
        "For swimmers with a valid prelim, replace their prelim with their fastest available race (including a final). A separate expanded-cohort check includes all swimmers with any valid race. Values below are matched differences in percentage points for splits 1 / 2 / 3 / 4.",
        "",
        "| Stroke | Prelim only | Best race, same swimmers | Best race, expanded cohort |",
        "|---|---|---|---|",
    ])
    for stroke in ("free", "back", "breast", "fly"):
        rows = [lookup.get((sample, stroke, "All")) for sample in ("LCM prelim", "LCM best, prelim cohort", "LCM all-best")]
        if all(rows):
            lines.append(f"| {stroke} | {differences(rows[0])} | {differences(rows[1])} | {differences(rows[2])} |")
    lines.extend([
        "",
        "The [full aggregate table](four_split_200_summary.csv) includes sex-specific results, counts, and 95% bootstrap intervals for each matched difference. Bootstrap draws resample swimmers within the exact-age/sex/stroke cells and rerank each draw. Small cells, especially 200-meter fly, have substantial uncertainty; the patterns are observational and do not prescribe an optimal pace.",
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
    with (OUT / "four_split_200_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=BASE_FIELDS + QUARTER_FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    (OUT / "four_split_200.md").write_text(report(summary, {key: len(rows) for key, rows in samples.items()}))
    print(f"Analyzed {len(prelim):,} 200-meter prelim and {len(samples['SCY single-race']):,} 200-yard swimmer-events")


if __name__ == "__main__":
    main()
