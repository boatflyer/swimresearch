"""Descriptive distance-freestyle pacing benchmarks from validated HY3 splits.

Reads existing local copies only. Writes aggregate statistics, never swimmer IDs.
"""

from __future__ import annotations

from swimresearch.research_storage import open_table, digest as table_digest, stored

import csv
import hashlib
import json
import math
import sqlite3
import statistics
from collections import defaultdict
from contextlib import closing

import numpy as np
from scipy.stats import wilcoxon

from swimresearch.analysis.analyze_200_evenness_broad import REMOTE, meet_class, normalized_meet_name, season_from_month
from swimresearch.analysis.analyze_illinois_pacing import OUT, RACES, read_races
from hytek_parser import parse_hy3
from swimresearch.illinois_results import STROKES, as_text, result_details
from swimresearch.research_storage import ROOT


SEGMENTS = {("Y", 500): 10, ("Y", 1000): 20, ("Y", 1650): 33,
            ("L", 400): 8, ("L", 800): 16, ("L", 1500): 15}
MIN_CELL = 16


def validated_segments(course: str, distance: int, seconds: float, splits: str | list) -> tuple[float, ...] | None:
    """Accept complete, equidistant cumulative splits ending at official time."""
    count = SEGMENTS.get((course, distance))
    if count is None or not math.isfinite(seconds) or seconds <= 0:
        return None
    try:
        entries = json.loads(splits) if isinstance(splits, str) else splits
        marks = [int(item["distance"]) for item in entries]
        times = [float(item["time_seconds"]) for item in entries]
    except (TypeError, ValueError, KeyError):
        return None
    if len(marks) != count or len(times) != count or not marks or not all(math.isfinite(t) for t in times):
        return None
    steps = [marks[0], *(b-a for a, b in zip(marks, marks[1:]))]
    if steps[0] <= 0 or len(set(steps)) != 1 or any(b <= a for a, b in zip(times, times[1:])):
        return None
    if times[0] <= 0 or abs(times[-1] - seconds) > .05:
        return None
    sections = [times[0], *(b-a for a, b in zip(times, times[1:-1])), seconds-times[-2]]
    return tuple(sections) if len(sections) == count and all(s > 0 for s in sections) else None


def half_ratio(sections: tuple[float, ...]) -> float:
    """Back/front time, interpolating the midpoint for odd-section 1650s."""
    midpoint = len(sections) // 2
    front = sum(sections[:midpoint])
    if len(sections) % 2:
        front += sections[midpoint] / 2
    return (sum(sections) - front) / front


def split_cv(sections: tuple[float, ...]) -> float:
    return statistics.pstdev(sections) / statistics.mean(sections)


def choose(selected: dict, key: tuple, row: dict) -> None:
    priority = (0 if row["round"] == "prelim" else 1, row["time"])
    if key not in selected or priority < selected[key][0]:
        selected[key] = (priority, row)


def official_rows() -> tuple[list[dict], set[tuple]]:
    selected = {}
    names = set()
    for source in read_races(RACES):
        year = int(source["series"][:4])
        names.add((year, source["course"], normalized_meet_name(source["meet_name"])))
        try:
            distance, age, seconds = int(source["distance"]), int(source["age"]), float(source["time_seconds"])
        except ValueError:
            continue
        if source["stroke"] != "free" or not 8 <= age <= 19 or source["gender"] not in {"M", "F"}:
            continue
        sections = validated_segments(source["course"], distance, seconds, source["split_times_seconds"])
        if sections is None:
            continue
        row = {"origin": "official", "meet_id": source["meet_id"], "year": year,
               "season": source["series"].split("-", 1)[1], "class": meet_class(source["meet_name"], source["meet_type"]),
               "swimmer_id": source["swimmer_id"], "course": source["course"], "distance": distance,
               "sex": source["gender"], "age": age, "time": seconds, "round": source["round"],
               "sections": sections, "ratio": half_ratio(sections), "cv": split_cv(sections),
               "cv_rest": split_cv(sections[1:])}
        choose(selected, (row["meet_id"], row["swimmer_id"], row["course"], distance), row)
    return [row for _, row in selected.values()], names


def remote_rows(official_names: set[tuple]) -> tuple[list[dict], dict]:
    paths = sorted(path for path in REMOTE.rglob("*") if path.is_file() and path.suffix.lower() == ".hy3")
    seen = set()
    meets = {}
    audit = {"files": len(paths), "byte_duplicates": 0, "official_overlaps": 0, "new_meets": 0}
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            audit["byte_duplicates"] += 1
            continue
        seen.add(digest)
        try:
            meet = parse_hy3(path).meet
        except ValueError:
            continue
        course = as_text(meet.course)
        if course not in {"Y", "L"} or meet.start_date is None:
            continue
        year = meet.start_date.year
        logical = (year, course, normalized_meet_name(meet.name or ""))
        if logical in official_names:
            audit["official_overlaps"] += 1
            continue
        swimmers = {id(swimmer): index for index, swimmer in enumerate(meet.swimmers.values())}
        selected = {}
        for event in meet.events.values():
            if event.relay or STROKES.get(as_text(event.stroke)) != "free":
                continue
            distance = int(event.distance)
            if (course, distance) not in SEGMENTS:
                continue
            for entry in event.entries:
                if entry.relay or len(entry.swimmers) != 1:
                    continue
                swimmer = next(iter(entry.swimmers.values()))
                team = meet.teams.get(swimmer.team_code)
                if (getattr(team, "region", "") or "").strip().upper() != "IL":
                    continue
                age, sex = swimmer.age, as_text(swimmer.gender).upper()
                if not age or not 8 <= int(age) <= 19 or sex not in {"M", "F"}:
                    continue
                swimmer_index = swimmers.get(id(swimmer))
                if swimmer_index is None:
                    continue
                for round_name in ("prelim", "finals"):
                    seconds = getattr(entry, f"{round_name}_time")
                    if (seconds is None or seconds <= 0 or getattr(entry, f"{round_name}_dq_info") is not None
                            or as_text(getattr(entry, f"{round_name}_course")) != course):
                        continue
                    _, _, _, _, splits = result_details(entry, round_name)
                    sections = validated_segments(course, distance, float(seconds), splits)
                    if sections is None:
                        continue
                    row = {"origin": "copied", "meet_id": digest[:16], "year": year,
                           "season": season_from_month(meet.start_date.month), "class": meet_class(meet.name or ""),
                           "swimmer_id": f"{digest[:16]}:{swimmer_index}", "course": course, "distance": distance,
                           "sex": sex, "age": int(age), "time": float(seconds), "round": round_name,
                           "sections": sections, "ratio": half_ratio(sections), "cv": split_cv(sections),
                           "cv_rest": split_cv(sections[1:])}
                    choose(selected, (swimmer_index, distance), row)
        rows = [row for _, row in selected.values()]
        if logical not in meets or len(rows) > len(meets[logical]):
            meets[logical] = rows
    audit["new_meets"] = sum(bool(rows) for rows in meets.values())
    return [row for rows in meets.values() for row in rows], audit


def benchmarks(rows: list[dict]) -> list[dict]:
    cells = defaultdict(list)
    for row in rows:
        key = (row["year"], row["season"], row["class"], row["course"], row["distance"], row["sex"], row["age"])
        cells[key].append(row)
    groups = defaultdict(lambda: {"all": [], "fast": [], "cells": 0})
    for key, cell in cells.items():
        if len(cell) < MIN_CELL:
            continue
        ranked = sorted(cell, key=lambda row: row["time"])
        fast = ranked[:len(ranked)//4]
        group = groups[(key[3], key[4])]
        group["all"].extend(ranked)
        group["fast"].extend(fast)
        group["cells"] += 1
    output = []
    for (course, distance), group in sorted(groups.items()):
        fast_ratios = [row["ratio"] for row in group["fast"]]
        if not fast_ratios:
            continue
        all_ratios = [row["ratio"] for row in group["all"]]
        low, median, high = np.quantile(fast_ratios, [.25, .5, .75])
        output.append({"course": course, "distance": distance, "cells": group["cells"],
                       "eligible_swims": len(group["all"]), "fast_swims": len(group["fast"]),
                       "fast_ratio_q25": round(float(low), 4), "fast_ratio_median": round(float(median), 4),
                       "fast_ratio_q75": round(float(high), 4),
                       "all_ratio_median": round(float(np.median(all_ratios)), 4),
                       "fast_cv_median_percent": round(100*float(np.median([r["cv"] for r in group["fast"]])), 2)})
    return output


def repeat_swim_check(rows: list[dict]) -> list[dict]:
    """Compare one fast/slow race per official swimmer, same year and exact age."""
    by_swimmer = defaultdict(list)
    for row in rows:
        if row["origin"] == "official":
            by_swimmer[(row["swimmer_id"], row["year"], row["course"], row["distance"], row["age"])].append(row)
    differences = defaultdict(list)
    for key, swims in by_swimmer.items():
        if len(swims) < 2:
            continue
        fast, slow = min(swims, key=lambda row: row["time"]), max(swims, key=lambda row: row["time"])
        if fast["time"] == slow["time"] or fast["meet_id"] == slow["meet_id"]:
            continue
        differences[(key[2], key[3])].append((100*(fast["cv"]-slow["cv"]),
                                             100*(fast["cv_rest"]-slow["cv_rest"]),
                                             fast["ratio"]-slow["ratio"]))
    output = []
    for (course, distance), values in sorted(differences.items()):
        cv, cv_rest, ratio = np.array(values).T
        output.append({"course": course, "distance": distance, "pairs": len(values),
                       "faster_more_even_percent": round(100*float(np.mean(cv < 0)), 1),
                       "median_fast_minus_slow_cv_points": round(float(np.median(cv)), 3),
                       "faster_more_even_rest_percent": round(100*float(np.mean(cv_rest < 0)), 1),
                       "median_fast_minus_slow_cv_rest_points": round(float(np.median(cv_rest)), 3),
                       "median_fast_minus_slow_ratio": round(float(np.median(ratio)), 4),
                       "cv_wilcoxon_p": float(wilcoxon(cv).pvalue),
                       "cv_rest_wilcoxon_p": float(wilcoxon(cv_rest).pvalue)})
    return output


def write_csv(name: str, rows: list[dict]) -> None:
    if not rows:
        return
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def archive_coverage() -> dict:
    """Count additional linked time-only races in the copied Swimcloud archive."""
    db = ROOT / "data/longitudinal/source_copies/sailboat_fmc_swimcloud.sqlite"
    linked = ROOT / "data/longitudinal/linked_results.csv"
    manifest = ROOT / "output/illinois_longitudinal/manifest.json"
    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as connection:
        connection.execute("PRAGMA query_only=ON")
        columns = {row[1] for row in connection.execute("PRAGMA table_info(results)")}
    counts = defaultdict(set)
    with open_table(linked) as stream:
        for row in csv.DictReader(stream):
            key = (row["course"], int(row["distance"]))
            if row["source"] == "sailboat_legacy" and row["stroke"] == "free" and key in SEGMENTS:
                counts[key].add((row["swimmer_id"], row["date"], row["time_seconds"]))
    dedup = json.loads(manifest.read_text()).get("deduplication", {})
    return {"split_fields": sorted(col for col in columns if "split" in col.casefold()),
            "linked_unique_races": {key: len(values) for key, values in counts.items()},
            "cross_source_removed": dedup.get("cross_source_rows_removed", 0)}


def report(summary: list[dict], repeats: list[dict], audit: dict, archive: dict) -> str:
    lines = ["# Distance freestyle pacing: descriptive split benchmarks", "",
             "Ratio = back-half time / front-half time. A value of 1.00 means equal half-times; 1.04 means the back half took 4% longer. For 1650y the midpoint is interpolated through the middle 50. Split CV measures unevenness across all listed sections.", "",
             "Data: Illinois swimmers ages 8–19 in the existing official HY3 collection plus additional read-only HY3 copies. Only complete, equidistant, monotone split sequences ending at the official finish time are used. One valid prelim (otherwise fastest timed swim) per swimmer/meet/event; no seed times. Fast group is the fastest quarter within year, season, meet class, course, distance, sex, and exact-age cells of at least 16 swims. Multiple years and repeated swimmers are pooled, so these are descriptive ranges, not causal optima or independent confidence intervals.", "",
             f"Copied source audit: {audit['files']} files, {audit['byte_duplicates']} byte duplicates, {audit['official_overlaps']} official-overlap files; {audit['new_meets']} additional meets with valid distance splits.", "",
             "| Course | Event | Eligible swims | Fast swims | Fast median ratio | Fast middle 50% | All-swim median |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['course']} | {r['distance']} | {r['eligible_swims']:,} | {r['fast_swims']:,} | {r['fast_ratio_median']:.3f} | {r['fast_ratio_q25']:.3f}–{r['fast_ratio_q75']:.3f} | {r['all_ratio_median']:.3f} |")
    lines.extend(["", "## Same-swimmer check (official records only)", "",
                  "Fastest versus slowest valid race by the same swimmer in the same calendar year, exact age and event, at different meets. Each swimmer-year contributes at most one pair. This controls fixed swimmer ability but not training, conditions, race strategy, or season timing; the p-values are exploratory and unadjusted across events.", "",
                  "| Course | Event | Pairs | Faster race more even | Median CV change (points) | More even excluding first section | Median CV change excl. first | Median half-ratio change | p (CV excl. first) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for r in repeats:
        if r["pairs"] < 10:
            continue
        p = "<0.0001" if r["cv_rest_wilcoxon_p"] < .0001 else f"{r['cv_rest_wilcoxon_p']:.4f}"
        lines.append(f"| {r['course']} | {r['distance']} | {r['pairs']} | {r['faster_more_even_percent']:.1f}% | {r['median_fast_minus_slow_cv_points']:+.3f} | {r['faster_more_even_rest_percent']:.1f}% | {r['median_fast_minus_slow_cv_rest_points']:+.3f} | {r['median_fast_minus_slow_ratio']:+.4f} | {p} |")
    lines.extend(["", "## Archived Swimcloud result coverage", "",
                  f"The archived Swimcloud CSV and SQLite database were already copied into the longitudinal dataset; the local and sailboat copies have identical hashes. The archived `results` table has no split-time fields. The longitudinal combination removed {archive['cross_source_removed']:,} exact cross-source race repeats before counting the remaining archived races below. These additional races have finish times but cannot supply a back/front ratio or split CV.", "",
                  "| Course | Event | Distinct linked archive races after cross-source deduplication | Races with archived splits |",
                  "|---|---:|---:|---:|"])
    for course, distance in sorted(SEGMENTS):
        lines.append(f"| {course} | {distance} | {archive['linked_unique_races'].get((course, distance), 0):,} | 0 |")
    lines.extend(["", "These ratios describe how successful swims were distributed. They do not establish that deliberately targeting the median will make a swimmer faster. Start-affected first sections, turns, varying split lengths between events, and selection into fast groups all matter. The 1500m is omitted from benchmark estimates if too few comparable cells qualify. A coach can use the range as a flag for unusually large fade, then test an individualized pacing change over comparable races or controlled sets.", ""])
    return "\n".join(lines)


def plot_benchmarks(summary: list[dict]) -> None:
    """Small scientific figure; ranges are within-group spread, not confidence intervals."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), sharey=True, layout="constrained")
    for ax, course, title in zip(axes, ("Y", "L"), ("Short-course yards", "Long-course meters")):
        events = sorted((r for r in summary if r["course"] == course), key=lambda r: r["distance"])
        xs = np.arange(len(events))
        med = np.array([r["fast_ratio_median"] for r in events])
        low = np.array([r["fast_ratio_q25"] for r in events])
        high = np.array([r["fast_ratio_q75"] for r in events])
        ax.errorbar(xs, med, yerr=[med-low, high-med], fmt="o", color="#17689b",
                    capsize=4, linewidth=2, label="Fast quarter: median and IQR")
        ax.scatter(xs, [r["all_ratio_median"] for r in events], marker="x", color="#ad5632",
                   s=45, label="All-swim median")
        ax.axhline(1, color="#777777", linewidth=1, linestyle="--")
        ax.set_xticks(xs, [str(r["distance"]) for r in events])
        ax.set_title(title)
        ax.set_xlabel("Freestyle distance")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Back-half / front-half time")
    axes[0].set_ylim(.985, 1.06)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.06), frameon=False)
    fig.suptitle("Observed pacing of fast Illinois distance swims", y=1.14, fontsize=12)
    fig.savefig(OUT / "long_distance_ratio_benchmarks.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    official, names = official_rows()
    copied, audit = remote_rows(names)
    summary = benchmarks(official + copied)
    repeats = repeat_swim_check(official)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv("long_distance_benchmarks.csv", summary)
    write_csv("long_distance_repeat_swims.csv", repeats)
    (OUT / "long_distance_pacing.md").write_text(report(summary, repeats, audit, archive_coverage()))
    plot_benchmarks(summary)
    print(f"Validated {len(official)} official and {len(copied)} copied distance swims; wrote aggregate report")


if __name__ == "__main__":
    main()
