"""Direct within-peer-group association between 200 time and split unevenness."""

from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

from swimresearch.analysis.analyze_200_evenness import METRICS, split_cv
from swimresearch.analysis.analyze_200_split_ratios import MIN_CELL_SWIMMERS, age_cells, selected_200_races
from swimresearch.analysis.analyze_illinois_pacing import OUT, RACES, read_races


FIELDS = [
    "sample", "course", "stroke", "sex", "metric", "eligible_cells",
    "eligible_swimmers", "positive_cells", "within_cell_rank_r", "ci_low", "ci_high",
]


def cell_percentile_ranks(cell: list[dict], metric: str) -> tuple[np.ndarray, np.ndarray]:
    """Rank total time and CV separately inside the same peer group."""
    count = len(cell)
    time = (rankdata([row["time"] for row in cell]) - 0.5) / count
    unevenness = (rankdata([split_cv(row, metric) for row in cell]) - 0.5) / count
    return time, unevenness


def pooled_rank_correlation(cells: list[list[dict]], metric: str) -> float:
    """Correlation of pooled *within-cell* ranks; positive means slower is more uneven."""
    ranked = [cell_percentile_ranks(cell, metric) for cell in cells]
    time = np.concatenate([pair[0] for pair in ranked])
    unevenness = np.concatenate([pair[1] for pair in ranked])
    if np.std(time) == 0 or np.std(unevenness) == 0:
        return float("nan")
    return float(np.corrcoef(time, unevenness)[0, 1])


def bootstrap_correlation(cells: list[list[dict]], metric: str, seed: int, repetitions: int = 600) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    estimates = np.empty(repetitions)
    for repetition in range(repetitions):
        sampled = [[cell[index] for index in rng.integers(0, len(cell), len(cell))] for cell in cells]
        estimates[repetition] = pooled_rank_correlation(sampled, metric)
    return tuple(float(value) for value in np.quantile(estimates, (0.025, 0.975)))


def summarize(sample: str, cells: dict[tuple, list[dict]]) -> list[dict]:
    grouped: dict[tuple, list[list[dict]]] = defaultdict(list)
    for (course, stroke, sex, _age), cell in sorted(cells.items()):
        grouped[(course, stroke, sex)].append(cell)
        grouped[(course, stroke, "All")].append(cell)
    summary = []
    for (course, stroke, sex), group in sorted(grouped.items()):
        for metric in METRICS:
            value = pooled_rank_correlation(group, metric)
            low, high = bootstrap_correlation(group, metric, seed=20260926 + sum(map(len, group)) + len(group))
            positive_cells = sum(pooled_rank_correlation([cell], metric) > 0 for cell in group)
            summary.append({
                "sample": sample, "course": course, "stroke": stroke, "sex": sex,
                "metric": metric, "eligible_cells": len(group),
                "eligible_swimmers": sum(map(len, group)), "positive_cells": positive_cells,
                "within_cell_rank_r": round(value, 3), "ci_low": round(low, 3), "ci_high": round(high, 3),
            })
    return summary


def report(summary: list[dict], sample_sizes: dict[str, int]) -> str:
    lookup = {(row["sample"], row["stroke"], row["sex"], row["metric"]): row for row in summary}
    lines = [
        "# Do more even 200 splits correlate with faster times?",
        "",
        "**Scope warning:** This 2026-only comparison uses long-course state championships but short-course summer regionals. Pool course and meet tier are confounded here. The [broader HY3 audit](evenness_200_broad.md) includes older regionals and additional copied meets and is the better source for yard–meter interpretation.",
        "",
        "**Sign convention:** this is the correlation between *race-time rank* and *split-unevenness rank*. A **positive** value means slower swimmers tend to have more uneven splits, or equivalently that more even splits tend to occur in faster swims. Zero means no rank relationship. Negative means faster swimmers tend to be more uneven. It is an association, not a causal pacing effect.",
        "",
        "Unevenness is the coefficient of variation of the four 50-split times (standard deviation divided by mean). We also calculate it for only splits 2–4 because the first 50 benefits from the start. Each swimmer is ranked separately within an exact-age, meet-sex, stroke, and course cell containing at least 16 swimmers; those within-cell percentile ranks are pooled before computing their correlation. Thus a 12-year-old is not compared with a 17-year-old. No seed times enter the analysis.",
        "",
        f"The main 200-meter sample is prelims only ({sample_sizes['LCM prelim']:,} valid swimmer-events); 200-yard results use one selected race per swimmer-event ({sample_sizes['SCY single-race']:,}). Intervals bootstrap within each peer cell and rerank the drawn races. They are unadjusted for the several strokes and metrics examined.",
        "",
        "| Course | Stroke | Eligible swimmers | Four-split rank correlation (95% CI) | Splits 2–4 correlation (95% CI) |",
        "|---|---|---:|---:|---:|",
    ]
    for sample in ("LCM prelim", "SCY single-race"):
        for stroke in ("free", "back", "breast", "fly"):
            first = lookup.get((sample, stroke, "All", "all_four"))
            later = lookup.get((sample, stroke, "All", "last_three"))
            if first and later:
                lines.append(
                    f"| {sample} | {stroke} | {first['eligible_swimmers']} | "
                    f"{first['within_cell_rank_r']:+.3f} ({first['ci_low']:+.3f} to {first['ci_high']:+.3f}) | "
                    f"{later['within_cell_rank_r']:+.3f} ({later['ci_low']:+.3f} to {later['ci_high']:+.3f}) |"
                )
    lines.extend([
        "",
        "## 200-meter race-selection sensitivity",
        "",
        "The same prelim swimmers' fastest available 200-meter race may be a final. The expanded cohort adds swimmers with any valid race. Correlations below are for all four splits / splits 2–4; a stable direction across these selections is more credible than one prelim-only result.",
        "",
        "| Stroke | Prelim only | Best race, same swimmers | Best race, expanded cohort |",
        "|---|---:|---:|---:|",
    ])
    for stroke in ("free", "back", "breast", "fly"):
        values = []
        for sample in ("LCM prelim", "LCM best, prelim cohort", "LCM all-best"):
            first = lookup.get((sample, stroke, "All", "all_four"))
            later = lookup.get((sample, stroke, "All", "last_three"))
            values.append(f"{first['within_cell_rank_r']:+.3f} / {later['within_cell_rank_r']:+.3f}" if first and later else "—")
        lines.append(f"| {stroke} | {values[0]} | {values[1]} | {values[2]} |")
    meter_free = lookup[("LCM prelim", "free", "All", "all_four")]
    yard_free = lookup[("SCY single-race", "free", "All", "all_four")]
    meter_free_late = lookup[("LCM prelim", "free", "All", "last_three")]
    yard_free_late = lookup[("SCY single-race", "free", "All", "last_three")]
    meter_breast = lookup[("LCM prelim", "breast", "All", "all_four")]
    meter_fly = lookup[("LCM prelim", "fly", "All", "all_four")]
    lines.extend([
        "",
        "## Interpretation",
        "",
        f"**Yes, especially for 200 freestyle:** more even splits correlate with faster times in both courses (within-peer-group rank correlations {meter_free['within_cell_rank_r']:+.3f} for meters and {yard_free['within_cell_rank_r']:+.3f} for yards). The relationship remains positive when the first 50 is excluded ({meter_free_late['within_cell_rank_r']:+.3f} and {yard_free_late['within_cell_rank_r']:+.3f}); the reported intervals for all four estimates exclude zero. All {yard_free['positive_cells']} eligible 200-yard freestyle age/sex cells have a positive four-split correlation.",
        "",
        f"The 200-meter breaststroke and butterfly associations are also positive ({meter_breast['within_cell_rank_r']:+.3f} and {meter_fly['within_cell_rank_r']:+.3f}), including on splits 2–4, but they do not reproduce clearly in yards. Backstroke is weak or inconsistent. The earlier fastest-quarter-versus-middle-third comparison can miss a relationship across the **full** time range, particularly if the slowest swimmers have the most uneven splits.",
        "",
        "This does not establish that intentionally equalizing splits will improve a swimmer's time. Better-conditioned swimmers may both swim faster and hold their pace better; starts, turns, and technique also contribute to the observed variation.",
    ])
    lines.extend([
        "",
        "The [aggregate table](evenness_200_correlation.csv) includes sex-specific results and how many exact-age/sex cells have a positive within-cell correlation. A rank correlation detects monotonic association, not the size of a time gain, and evenness may reflect fatigue, starts, turns, technique, fitness, or race strategy. Pool length and turns differ, so yards and meters are not combined.",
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
    with (OUT / "evenness_200_correlation.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    (OUT / "evenness_200_correlation.md").write_text(report(summary, {key: len(rows) for key, rows in samples.items()}))
    print(f"Correlated {len(prelim):,} 200-meter prelim and {len(samples['SCY single-race']):,} 200-yard swimmer-events")


if __name__ == "__main__":
    main()
