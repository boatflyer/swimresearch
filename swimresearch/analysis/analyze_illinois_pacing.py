"""Analyze within-meet finals and cross-meet pacing in Illinois HY3 results.

Only individual, timed 100/200 races with validated cumulative splits enter
pacing comparisons. Seed times are intentionally not used.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from swimresearch.illinois_results import DATA as ILLINOIS_DATA
from swimresearch.research_storage import ROOT


OUT = ROOT / "output/illinois_pacing"
RACES = ILLINOIS_DATA / "times.csv"
AGE_BANDS = ((8, 10), (11, 12), (13, 14), (15, 16), (17, 19), (20, 100))
ROUND_ORDER = {"finals": 0, "prelim": 1, "swimoff": 2}
PRELIM_FIELDS = [
    "course", "distance", "stroke", "sex", "paired_races", "final_faster_percent",
    "median_final_time_gain_percent", "gain_ci_low", "gain_ci_high",
    "paired_with_valid_splits", "median_first_half_gain_percent",
    "median_second_half_gain_percent", "median_final_minus_prelim_fade_points",
    "fade_ci_low", "fade_ci_high",
]
CROSS_FIELDS = [
    "course", "distance", "stroke", "sex", "paired_meets", "same_round_pairs", "same_age_pairs",
    "median_fast_minus_slow_fade_points", "fade_ci_low", "fade_ci_high",
    "faster_race_has_less_fade_percent", "median_time_gap_percent",
    "median_first_half_gain_percent", "median_second_half_gain_percent",
]
AGE_FIELDS = [
    "course", "distance", "stroke", "sex", "age_band", "races",
    "median_second_half_share_percent", "median_fade_percent",
]


def read_races(path: Path) -> list[dict]:
    from swimresearch.research_storage import iter_rows
    return list(iter_rows(path))


def validated_halves(row: dict) -> tuple[float, float] | None:
    """Return first and second half times from complete cumulative splits."""
    distance = int(row["distance"])
    if row["course"] not in {"Y", "L"} or distance not in {100, 200} or not row["split_times_seconds"]:
        return None
    try:
        splits = json.loads(row["split_times_seconds"])
        distances = [int(item["distance"]) for item in splits]
        times = [float(item["time_seconds"]) for item in splits]
        result = float(row["time_seconds"])
    except (ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None
    if (len(splits) != distance // 50 or not times or
            not all(math.isfinite(value) and value > 0 for value in times) or
            not math.isfinite(result) or result <= 0 or
            abs(times[-1] - result) > 0.05 or
            any(later <= earlier for earlier, later in zip(times, times[1:])) or
            any(later <= earlier for earlier, later in zip(distances, distances[1:]))):
        return None
    steps = [distances[0], *(later - earlier for earlier, later in zip(distances, distances[1:]))]
    if len(set(steps)) != 1:
        return None
    first, second = times[len(times) // 2 - 1], result - times[len(times) // 2 - 1]
    if first <= 0 or second <= 0:
        return None
    return first, second


def fade_points(first: float, second: float) -> float:
    """Positive means the back half took a larger share of the race time."""
    return 100 * (second - first) / (first + second)


def unique_prelim_final_pairs(races: list[dict]) -> list[tuple[dict, dict]]:
    grouped: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    fields = ("swimmer_id", "meet_id", "course", "gender", "stroke", "distance", "event_age_min", "event_age_max")
    for row in races:
        grouped[tuple(row[field] for field in fields)][row["round"]].append(row)
    return [
        (rounds["prelim"][0], rounds["finals"][0])
        for rounds in grouped.values()
        if len(rounds["prelim"]) == 1 and len(rounds["finals"]) == 1
        and rounds["prelim"][0]["date"]
        and rounds["prelim"][0]["date"] == rounds["finals"][0]["date"]
    ]


def prelim_records(pairs: list[tuple[dict, dict]]) -> list[dict]:
    records = []
    for early, final in pairs:
        early_time, final_time = float(early["time_seconds"]), float(final["time_seconds"])
        record = {
            "swimmer_id": early["swimmer_id"], "course": early["course"],
            "distance": int(early["distance"]), "stroke": early["stroke"],
            "sex": early["gender"],
            "time_gain_percent": 100 * (early_time - final_time) / early_time,
        }
        early_halves, final_halves = validated_halves(early), validated_halves(final)
        if early_halves and final_halves:
            record.update({
                "first_gain_percent": 100 * (early_halves[0] - final_halves[0]) / early_halves[0],
                "second_gain_percent": 100 * (early_halves[1] - final_halves[1]) / early_halves[1],
                "fade_change_points": fade_points(*final_halves) - fade_points(*early_halves),
            })
        records.append(record)
    return records


def best_per_meet(races: list[dict]) -> list[dict]:
    """Choose one valid result per swimmer/meet/event, favoring the timed final."""
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in races:
        if not row["date"] or validated_halves(row) is None:
            continue
        key = (row["swimmer_id"], row["meet_id"], row["course"], row["stroke"], row["distance"])
        grouped[key].append(row)
    chosen = []
    for candidates in grouped.values():
        candidates.sort(key=lambda row: (ROUND_ORDER.get(row["round"], 99), float(row["time_seconds"])))
        chosen.append(candidates[0])
    return chosen


def cross_meet_records(races: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in best_per_meet(races):
        key = (row["swimmer_id"], row["date"][:4], row["course"], row["stroke"], row["distance"])
        grouped[key].append(row)
    records = []
    for (swimmer_id, _, course, stroke, distance), meets in grouped.items():
        if len(meets) < 2:
            continue
        meets.sort(key=lambda row: float(row["time_seconds"]))
        fast, slow = meets[0], meets[-1]
        fast_halves, slow_halves = validated_halves(fast), validated_halves(slow)
        fast_time, slow_time = float(fast["time_seconds"]), float(slow["time_seconds"])
        records.append({
            "swimmer_id": swimmer_id, "course": course, "distance": int(distance),
            "stroke": stroke, "sex": fast["gender"],
            "same_round": fast["round"] == slow["round"],
            "same_age": fast["age"] == slow["age"],
            "fade_change_points": fade_points(*fast_halves) - fade_points(*slow_halves),
            "time_gap_percent": 100 * (slow_time - fast_time) / slow_time,
            "first_gain_percent": 100 * (slow_halves[0] - fast_halves[0]) / slow_halves[0],
            "second_gain_percent": 100 * (slow_halves[1] - fast_halves[1]) / slow_halves[1],
        })
    return records


def bootstrap_median(records: list[dict], field: str, seed: int, repetitions: int = 2000) -> tuple[float, float]:
    """Resample swimmers, rather than treating their several events as independent."""
    by_swimmer: dict[str, list[float]] = defaultdict(list)
    for row in records:
        by_swimmer[row["swimmer_id"]].append(row[field])
    clusters = [np.asarray(values, dtype=float) for values in by_swimmer.values()]
    if not clusters:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    medians = np.empty(repetitions)
    for draw in range(repetitions):
        selected = rng.integers(0, len(clusters), len(clusters))
        medians[draw] = np.median(np.concatenate([clusters[index] for index in selected]))
    low, high = np.quantile(medians, [0.025, 0.975])
    return float(low), float(high)


def group_summary(records: list[dict], kind: str) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in records:
        grouped[(row["course"], row["distance"], row["stroke"], row["sex"])].append(row)
    summary = []
    for (course, distance, stroke, sex), rows in sorted(grouped.items()):
        if kind == "prelim":
            split_rows = [row for row in rows if "fade_change_points" in row]
            gain_low, gain_high = bootstrap_median(rows, "time_gain_percent", 20260927)
            fade_low, fade_high = bootstrap_median(split_rows, "fade_change_points", 20260928)
            summary.append({
                "course": course, "distance": distance, "stroke": stroke, "sex": sex,
                "paired_races": len(rows),
                "final_faster_percent": round(100 * sum(row["time_gain_percent"] > 0 for row in rows) / len(rows), 1),
                "median_final_time_gain_percent": round(float(np.median([row["time_gain_percent"] for row in rows])), 2),
                "gain_ci_low": round(gain_low, 2), "gain_ci_high": round(gain_high, 2),
                "paired_with_valid_splits": len(split_rows),
                "median_first_half_gain_percent": round(float(np.median([row["first_gain_percent"] for row in split_rows])), 2) if split_rows else "",
                "median_second_half_gain_percent": round(float(np.median([row["second_gain_percent"] for row in split_rows])), 2) if split_rows else "",
                "median_final_minus_prelim_fade_points": round(float(np.median([row["fade_change_points"] for row in split_rows])), 2) if split_rows else "",
                "fade_ci_low": round(fade_low, 2) if split_rows else "",
                "fade_ci_high": round(fade_high, 2) if split_rows else "",
            })
        else:
            if len(rows) < 10:
                continue
            low, high = bootstrap_median(rows, "fade_change_points", 20260929)
            summary.append({
                "course": course, "distance": distance, "stroke": stroke, "sex": sex,
                "paired_meets": len(rows), "same_round_pairs": sum(row["same_round"] for row in rows),
                "same_age_pairs": sum(row["same_age"] for row in rows),
                "median_fast_minus_slow_fade_points": round(float(np.median([row["fade_change_points"] for row in rows])), 2),
                "fade_ci_low": round(low, 2), "fade_ci_high": round(high, 2),
                "faster_race_has_less_fade_percent": round(100 * sum(row["fade_change_points"] < 0 for row in rows) / len(rows), 1),
                "median_time_gap_percent": round(float(np.median([row["time_gap_percent"] for row in rows])), 2),
                "median_first_half_gain_percent": round(float(np.median([row["first_gain_percent"] for row in rows])), 2),
                "median_second_half_gain_percent": round(float(np.median([row["second_gain_percent"] for row in rows])), 2),
            })
    return summary


def age_summary(races: list[dict]) -> list[dict]:
    groups: dict[tuple, list[float]] = defaultdict(list)
    for row in races:
        halves = validated_halves(row)
        if halves is None or not row["age"]:
            continue
        age = int(row["age"])
        band = next((f"{low}–{high}" for low, high in AGE_BANDS if low <= age <= high), None)
        if band is None:
            continue
        key = (row["course"], int(row["distance"]), row["stroke"], row["gender"], band)
        groups[key].append(100 * halves[1] / sum(halves))
    output = []
    for (course, distance, stroke, sex, band), values in sorted(groups.items()):
        if len(values) < 30:
            continue
        share = float(np.median(values))
        output.append({
            "course": course, "distance": distance, "stroke": stroke,
            "sex": sex, "age_band": band, "races": len(values),
            "median_second_half_share_percent": round(share, 2),
            "median_fade_percent": round(2 * share - 100, 2),
        })
    return output


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def report(races: list[dict], prelim: list[dict], cross: list[dict], prelim_summary: list[dict],
           cross_summary: list[dict], age: list[dict]) -> str:
    split_total = sum(bool(row["split_times_seconds"]) and row["distance"] in {"100", "200"} for row in races)
    split_valid = sum(validated_halves(row) is not None for row in races)
    prelim_split = [row for row in prelim if "fade_change_points" in row]
    same_day_100y = [row for row in prelim_split if row["course"] == "Y" and row["distance"] == 100]
    same_age_yards = [row for row in cross if row["course"] == "Y" and row["same_age"]]
    same_age_low, same_age_high = bootstrap_median(same_age_yards, "fade_change_points", 20261003)
    lines = [
        "# Illinois swimming pacing: finals and repeat meets",
        "",
        f"From the official Illinois HY3 results, {split_valid:,} of {split_total:,} 100/200 race rows with split data passed checks for the expected number of cumulative sections, increasing times and distances, positive halves, and a final split matching the recorded result. Seed times were not used. Source split-distance codes are not consistently physical yards/meters, so the analysis uses ordered sections only.",
        "",
        "## 1. Prelim to final in the same meet",
        "",
        f"There are {len(prelim):,} unambiguous same-swimmer/event/meet pairs, all on the same day, including {len(prelim_split):,} with valid splits in both races. Finals were faster in {100 * np.mean([row['time_gain_percent'] > 0 for row in prelim]):.1f}% of pairs; the median gain was {np.median([row['time_gain_percent'] for row in prelim]):.2f}%. A positive time gain means the final was faster. Fade is `100 × (back-half time − front-half time) / total time`; a negative final-minus-prelim fade change means the final was more evenly paced. Intervals below resample swimmers, so multiple events by one swimmer remain clustered.",
        "",
        "| Course | Distance | Pairs | Final faster | Median final gain | 95% interval | Split pairs | Median fade change (points) | 95% interval |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for course, distance in sorted({(row["course"], row["distance"]) for row in prelim}):
        rows = [row for row in prelim if row["course"] == course and row["distance"] == distance]
        if not rows:
            continue
        splits = [row for row in rows if "fade_change_points" in row]
        gain_low, gain_high = bootstrap_median(rows, "time_gain_percent", 20260930)
        if splits:
            fade_low, fade_high = bootstrap_median(splits, "fade_change_points", 20261001)
            fade = f"{np.median([row['fade_change_points'] for row in splits]):.2f}"
            fade_ci = f"{fade_low:.2f} to {fade_high:.2f}"
        else:
            fade, fade_ci = "—", "—"
        lines.append(
            f"| {course} | {distance} | {len(rows)} | {100 * np.mean([row['time_gain_percent'] > 0 for row in rows]):.1f}% | "
            f"{np.median([row['time_gain_percent'] for row in rows]):.2f}% | {gain_low:.2f}% to {gain_high:.2f}% | "
            f"{len(splits)} | {fade} | {fade_ci} |"
        )
    lines.extend([
        "",
        f"In the {len(same_day_100y)} yard-course 100 pairs with valid splits, the median first-half gain was {np.median([row['first_gain_percent'] for row in same_day_100y]):.2f}% versus {np.median([row['second_gain_percent'] for row in same_day_100y]):.2f}% in the second half. These are small changes, but they show why a faster final should not automatically be called a better-paced finish.",
        "",
        "## 2. Pacing across separate meets",
        "",
        f"For {len(cross):,} same-swimmer/year/event/course comparisons at different meets, we selected one result per meet (a valid final when available, otherwise a prelim) and compared the faster and slower meet. A negative fade difference means the faster race allocated less of its time to the back half. All {sum(row['course'] == 'Y' for row in cross):,} yard-course pairs compare the same round type at both meets. Only {sum(row['course'] == 'L' for row in cross)} long-course pairs exist, so the main table omits them. This is an association, not proof that changing pacing caused the faster time; meet conditions, training state, and the choice of the fastest race matter.",
        "",
        "| Course | Distance | Matched meet pairs | Faster race less fade | Median first-half gain | Median second-half gain | Median fade difference (points) | 95% interval |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for course, distance in (("Y", 100), ("Y", 200)):
        rows = [row for row in cross if row["course"] == course and row["distance"] == distance]
        if not rows:
            continue
        low, high = bootstrap_median(rows, "fade_change_points", 20261002)
        lines.append(
            f"| {course} | {distance} | {len(rows)} | "
            f"{100 * np.mean([row['fade_change_points'] < 0 for row in rows]):.1f}% | "
            f"{np.median([row['first_gain_percent'] for row in rows]):.2f}% | "
            f"{np.median([row['second_gain_percent'] for row in rows]):.2f}% | "
            f"{np.median([row['fade_change_points'] for row in rows]):.2f} | {low:.2f} to {high:.2f} |"
        )
    lines.extend([
        "",
        f"As a sensitivity check, the {len(same_age_yards):,} yard-course pairs with the **same displayed age** at both meets had a median fast-minus-slow fade difference of {np.median([row['fade_change_points'] for row in same_age_yards]):.2f} points ({same_age_low:.2f} to {same_age_high:.2f}). This is similar to the unrestricted yard-course result, but meets can still differ by several months and conditions.",
        "",
        "The [event/sex tables](prelim_final_summary.csv) and [cross-meet tables](cross_meet_summary.csv) preserve stroke-specific results. The [age-band pacing table](age_pacing_summary.csv) describes back-half share by event and age; it should not be read as an individual development curve because participation and meet composition vary by age.",
        "",
        "## Interpretation limits",
        "",
        "Finalists are selected by preliminary performance, and split coverage is not uniform. Faster/slower race comparisons deliberately select an extreme and can reflect chance. The back-half share includes the start and turns, not just swimming speed; with no video or training measures, we cannot identify the mechanism. Results describe the observed Illinois championship cohort, not all swimmers or an optimal pacing prescription.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    races = read_races(RACES)
    prelim = prelim_records(unique_prelim_final_pairs(races))
    cross = cross_meet_records(races)
    prelim_summary = group_summary(prelim, "prelim")
    cross_summary = group_summary(cross, "cross")
    age = age_summary(races)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "prelim_final_summary.csv", PRELIM_FIELDS, prelim_summary)
    write_csv(OUT / "cross_meet_summary.csv", CROSS_FIELDS, cross_summary)
    write_csv(OUT / "age_pacing_summary.csv", AGE_FIELDS, age)
    (OUT / "report.md").write_text(report(races, prelim, cross, prelim_summary, cross_summary, age))
    print(f"Analyzed {len(prelim):,} prelim/final pairs and {len(cross):,} separate-meet pacing pairs")


if __name__ == "__main__":
    main()
