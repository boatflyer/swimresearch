"""Compare fast 200-yard/meter swims with median-time split ratios.

The primary 2026 long-course-meter analysis uses prelims only, avoiding an
extra finals opportunity for some swimmers. Short-course-yard results contain
only a single finals row per swimmer/event. All-best LCM is a sensitivity run.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from swimresearch.analysis.analyze_illinois_pacing import OUT, RACES, read_races, validated_halves


MIN_CELL_SWIMMERS = 16
SUMMARY_FIELDS = [
    "sample", "course", "stroke", "sex", "eligible_cells", "eligible_swimmers",
    "fast_quartile_swimmers", "median_fast_split_ratio", "median_middle_split_ratio",
    "fast_vs_middle_ratio_percent", "ci_low", "ci_high",
    "fast_vs_all_median_ratio_percent", "fast_lower_ratio_percent",
    "median_front_half_gain_percent", "median_back_half_gain_percent",
]
CELL_FIELDS = [
    "sample", "course", "stroke", "sex", "age", "swimmers",
    "fast_swimmers", "middle_swimmers", "median_fast_split_ratio",
    "median_middle_split_ratio", "median_all_split_ratio",
    "fast_vs_middle_ratio_percent",
]


def validated_200_quarters(row: dict) -> tuple[float, float, float, float] | None:
    """Convert validated cumulative 200 splits to four individual 50s."""
    if row["distance"] != "200" or validated_halves(row) is None:
        return None
    cumulative = [float(item["time_seconds"]) for item in json.loads(row["split_times_seconds"])]
    quarters = (
        cumulative[0], cumulative[1] - cumulative[0],
        cumulative[2] - cumulative[1], float(row["time_seconds"]) - cumulative[2],
    )
    return quarters if all(value > 0 for value in quarters) else None


def selected_200_races(races: list[dict], sample: str) -> list[dict]:
    if sample not in {"LCM prelim", "LCM all-best", "SCY single-race"}:
        raise ValueError(f"Unknown sample: {sample}")
    chosen = {}
    for row in races:
        if row["series"] != "2026-summer" or row["distance"] != "200":
            continue
        if sample.startswith("LCM") and row["course"] != "L":
            continue
        if sample == "SCY single-race" and row["course"] != "Y":
            continue
        if sample == "LCM prelim" and row["round"] != "prelim":
            continue
        quarters = validated_200_quarters(row)
        if quarters is None or not row["age"] or not 8 <= int(row["age"]) <= 19:
            continue
        halves = (quarters[0] + quarters[1], quarters[2] + quarters[3])
        key = (row["swimmer_id"], row["course"], row["stroke"])
        if key not in chosen or float(row["time_seconds"]) < chosen[key]["time"]:
            chosen[key] = {
                "swimmer_id": row["swimmer_id"], "course": row["course"],
                "stroke": row["stroke"], "sex": row["gender"], "age": int(row["age"]),
                "time": float(row["time_seconds"]), "front": halves[0], "back": halves[1],
                "ratio": halves[1] / halves[0], "quarters": quarters,
            }
    return list(chosen.values())


def age_cells(rows: list[dict]) -> dict[tuple, list[dict]]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["course"], row["stroke"], row["sex"], row["age"])].append(row)
    return {key: group for key, group in grouped.items() if len(group) >= MIN_CELL_SWIMMERS}


def cell_comparison(rows: list[dict]) -> tuple[list[dict], dict]:
    sorted_rows = sorted(rows, key=lambda row: (row["time"], row["swimmer_id"]))
    count = len(sorted_rows)
    fast = sorted_rows[:count // 4]
    middle = sorted_rows[count // 3:math.ceil(2 * count / 3)]
    mid_ratio = float(np.median([row["ratio"] for row in middle]))
    all_ratio = float(np.median([row["ratio"] for row in sorted_rows]))
    mid_front = float(np.median([row["front"] for row in middle]))
    mid_back = float(np.median([row["back"] for row in middle]))
    comparisons = [{
        "swimmer_id": row["swimmer_id"], "ratio": row["ratio"],
        "middle_ratio": mid_ratio,
        "ratio_vs_middle_pct": 100 * (row["ratio"] / mid_ratio - 1),
        "ratio_vs_all_pct": 100 * (row["ratio"] / all_ratio - 1),
        "front_gain_pct": 100 * (1 - row["front"] / mid_front),
        "back_gain_pct": 100 * (1 - row["back"] / mid_back),
    } for row in fast]
    detail = {
        "swimmers": count, "fast_swimmers": len(fast), "middle_swimmers": len(middle),
        "median_fast_split_ratio": round(float(np.median([row["ratio"] for row in fast])), 4),
        "median_middle_split_ratio": round(mid_ratio, 4),
        "median_all_split_ratio": round(all_ratio, 4),
        "fast_vs_middle_ratio_percent": round(float(np.median([row["ratio_vs_middle_pct"] for row in comparisons])), 2),
    }
    return comparisons, detail


def bootstrap_group(cells: list[list[dict]], seed: int, repetitions: int = 1500) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    medians = []
    for _ in range(repetitions):
        values = []
        for cell in cells:
            draw = [cell[index] for index in rng.integers(0, len(cell), len(cell))]
            comparisons, _ = cell_comparison(draw)
            values.extend(row["ratio_vs_middle_pct"] for row in comparisons)
        medians.append(float(np.median(values)))
    low, high = np.quantile(medians, (0.025, 0.975))
    return float(low), float(high)


def summarize(sample: str, cells: dict[tuple, list[dict]]) -> tuple[list[dict], list[dict]]:
    cell_details = []
    grouped: dict[tuple, list[tuple[list[dict], list[dict]]]] = defaultdict(list)
    for (course, stroke, sex, age), cell in sorted(cells.items()):
        comparisons, detail = cell_comparison(cell)
        cell_details.append({
            "sample": sample, "course": course, "stroke": stroke,
            "sex": sex, "age": age, **detail,
        })
        grouped[(course, stroke, sex)].append((cell, comparisons))
        grouped[(course, stroke, "All")].append((cell, comparisons))
    summary = []
    for (course, stroke, sex), entries in sorted(grouped.items()):
        fast = [row for _, comparisons in entries for row in comparisons]
        reference_cells = [cell for cell, _ in entries]
        low, high = bootstrap_group(reference_cells, seed=20260926 + len(fast))
        summary.append({
            "sample": sample, "course": course, "stroke": stroke, "sex": sex,
            "eligible_cells": len(entries),
            "eligible_swimmers": sum(len(cell) for cell in reference_cells),
            "fast_quartile_swimmers": len(fast),
            "median_fast_split_ratio": round(float(np.median([row["ratio"] for row in fast])), 4),
            "median_middle_split_ratio": round(float(np.median([row["middle_ratio"] for row in fast])), 4),
            "fast_vs_middle_ratio_percent": round(float(np.median([row["ratio_vs_middle_pct"] for row in fast])), 2),
            "ci_low": round(low, 2), "ci_high": round(high, 2),
            "fast_vs_all_median_ratio_percent": round(float(np.median([row["ratio_vs_all_pct"] for row in fast])), 2),
            "fast_lower_ratio_percent": round(100 * sum(row["ratio_vs_middle_pct"] < 0 for row in fast) / len(fast), 1),
            "median_front_half_gain_percent": round(float(np.median([row["front_gain_pct"] for row in fast])), 2),
            "median_back_half_gain_percent": round(float(np.median([row["back_gain_pct"] for row in fast])), 2),
        })
    return summary, cell_details


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def report(summary: list[dict], details: list[dict], samples: dict[str, int]) -> str:
    lookup = {(row["sample"], row["stroke"], row["sex"]): row for row in summary}
    lines = [
        "# Split ratios in fast 200-yard and 200-meter swims",
        "",
        "We use results from [Illinois Swimming's 2026 summer championships](https://www.gomotionapp.com/team/ilslsc/page/events/championship-meets). The split ratio is `back-half time / front-half time`: 1.00 is even halves, and a higher number means a slower back half. Split records must contain four increasing cumulative sections and finish at the official race time. No seed times enter this analysis.",
        "",
        f"The main 200-meter long-course sample uses **prelims only** ({samples['LCM prelim']:,} distinct swimmer-events with valid splits), so finalists do not receive an extra opportunity to post a best race. The 200-yard short-course sample has one recorded race per swimmer-event ({samples['SCY single-race']:,}). For each course, stroke, meet sex, and **exact age**, cells with at least {MIN_CELL_SWIMMERS} swimmers are ranked by total time. We compare the fastest quarter with the middle third of race times, using the middle group's median split ratio as the reference. This is a peer comparison, not a within-swimmer pacing intervention.",
        "",
        "| Course/sample | Stroke | Fast swimmers | Fast median ratio | Middle-time median ratio | Fast vs middle | Fast vs all-swimmer median | Bootstrap 95% interval for fast vs middle |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sample in ("LCM prelim", "SCY single-race"):
        for stroke in ("free", "back", "breast", "fly"):
            row = lookup.get((sample, stroke, "All"))
            if row is None:
                continue
            lines.append(
                f"| {sample} | {stroke} | {row['fast_quartile_swimmers']} | "
                f"{row['median_fast_split_ratio']:.3f} | {row['median_middle_split_ratio']:.3f} | "
                f"{row['fast_vs_middle_ratio_percent']:+.1f}% | "
                f"{row['fast_vs_all_median_ratio_percent']:+.1f}% | "
                f"{row['ci_low']:+.1f}% to {row['ci_high']:+.1f}% |"
            )
    lines.extend([
        "",
        "Negative percentages mean the fast group had a **lower** back/front ratio—less relative late-race slowdown. ‘Middle-time’ means swimmers ranked in the middle third by total race time; ‘all-swimmer median’ is the median ratio of the entire matched cell. Differences are computed within each exact-age/sex/stroke cell before pooling, so they need not equal the quotient of the two displayed pooled medians. Intervals resample swimmers within those cells and rerank the sampled races.",
        "",
        "## Finals/opportunity sensitivity for 200 meters",
        "",
        f"For the same {samples['LCM prelim']:,} swimmer-events with a valid prelim, we can substitute their fastest available race, including a final if it was faster. We also show all {samples['LCM all-best']:,} swimmer-events with any valid race; that larger sample adds finals-only swimmers. These two checks separate the extra-race opportunity from the changed cohort.",
        "",
        "| Stroke | Prelim-only fast vs middle | Best race, same swimmers | Best race, expanded cohort |",
        "|---|---:|---:|---:|",
    ])
    for stroke in ("free", "back", "breast", "fly"):
        early = lookup.get(("LCM prelim", stroke, "All"))
        matched = lookup.get(("LCM best, prelim cohort", stroke, "All"))
        all_best = lookup.get(("LCM all-best", stroke, "All"))
        if early and matched and all_best:
            lines.append(
                f"| {stroke} | {early['fast_vs_middle_ratio_percent']:+.1f}% | "
                f"{matched['fast_vs_middle_ratio_percent']:+.1f}% | {all_best['fast_vs_middle_ratio_percent']:+.1f}% |"
            )
    lines.extend([
        "",
        "The [full event/sex summary](split_ratio_200_summary.csv) includes exact counts, the proportion of fast swimmers below their cell's median ratio, and front- versus back-half time gains. The [cell audit](split_ratio_200_cells.csv) shows which ages qualified. Results for yards and meters are kept separate: pool length and turns change the meaning of a 200 race. The 200-meter sample is one 2026 championship season, and fast swimmers may differ in training, technique, and race selection; the ratio is descriptive, not an optimal pacing target.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    races = read_races(RACES)
    summary, details, samples = [], [], {}
    prelim = selected_200_races(races, "LCM prelim")
    all_best = selected_200_races(races, "LCM all-best")
    prelim_keys = {(row["swimmer_id"], row["course"], row["stroke"]) for row in prelim}
    matched_best = [row for row in all_best if (row["swimmer_id"], row["course"], row["stroke"]) in prelim_keys]
    selections = {
        "LCM prelim": prelim,
        "LCM best, prelim cohort": matched_best,
        "LCM all-best": all_best,
        "SCY single-race": selected_200_races(races, "SCY single-race"),
    }
    for sample, selected in selections.items():
        samples[sample] = len(selected)
        rows, cells = summarize(sample, age_cells(selected))
        summary.extend(rows)
        details.extend(cells)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "split_ratio_200_summary.csv", SUMMARY_FIELDS, summary)
    write_csv(OUT / "split_ratio_200_cells.csv", CELL_FIELDS, details)
    (OUT / "split_ratio_200.md").write_text(report(summary, details, samples))
    print(f"Analyzed {samples['LCM prelim']:,} 200-meter prelim and {samples['SCY single-race']:,} 200-yard swimmer-events")


if __name__ == "__main__":
    main()
