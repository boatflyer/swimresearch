"""Audit every copied HY3 source and correlate 200 split evenness within meets.

Raw HY3 may contain minors' identifying details. This module reads only the
existing copies under data/ and writes aggregate tables under output/.
"""

from __future__ import annotations

import csv
import hashlib
import re
from collections import defaultdict
from pathlib import Path

from hytek_parser import parse_hy3

from swimresearch.analysis.analyze_200_evenness_correlation import pooled_rank_correlation
from swimresearch.analysis.analyze_200_split_ratios import MIN_CELL_SWIMMERS, age_cells, validated_200_quarters
from swimresearch.analysis.analyze_illinois_pacing import OUT, RACES, read_races
from swimresearch.illinois_results import STROKES, as_text, result_details
from swimresearch.research_storage import ROOT


REMOTE = ROOT / "data/remote_hy3/source_copies"
FIELDS = ["scope", "year", "course", "meet_class", "stroke", "eligible_meets", "eligible_cells", "eligible_swimmer_events", "all_four_rank_r", "last_three_rank_r"]


def normalized_meet_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.casefold())


def season_from_month(month: int) -> str:
    if month <= 4:
        return "winter"
    if month <= 9:
        return "summer"
    return "fall"


def meet_class(name: str, official_type: str = "") -> str:
    lower = name.casefold()
    if official_type == "regional" or "regional" in lower:
        return "regional"
    if official_type in {"senior", "state_championship"} or (
        ("illinois" in lower or "isi" in lower or "ihsa" in lower)
        and ("champ" in lower or "state" in lower)
    ):
        return "illinois_championship"
    return "other_meet"


def choose(selected: dict, key: tuple, row: dict) -> None:
    """Use a valid prelim when available; otherwise one fastest timed swim."""
    priority = (0 if row["round"] == "prelim" else 1, row["time"])
    if key not in selected or priority < selected[key][0]:
        selected[key] = (priority, row)


def official_meets() -> tuple[dict[str, list[dict]], set[tuple]]:
    selected: dict[tuple, tuple[tuple, dict]] = {}
    names: set[tuple] = set()
    for source in read_races(RACES):
        year = int(source["series"][:4])
        names.add((year, source["course"], normalized_meet_name(source["meet_name"])))
        if source["distance"] != "200" or not source["age"] or not 8 <= int(source["age"]) <= 19:
            continue
        quarters = validated_200_quarters(source)
        if quarters is None:
            continue
        row = {
            "meet_id": f"official:{source['meet_id']}", "year": year,
            "season": source["series"].split("-", 1)[1],
            "course": source["course"], "meet_class": meet_class(source["meet_name"], source["meet_type"]),
            "swimmer_id": source["swimmer_id"], "stroke": source["stroke"],
            "sex": source["gender"], "age": int(source["age"]),
            "time": float(source["time_seconds"]), "quarters": quarters,
            "round": source["round"],
        }
        key = (row["meet_id"], row["swimmer_id"], row["course"], row["stroke"])
        choose(selected, key, row)
    by_meet: dict[str, list[dict]] = defaultdict(list)
    for _, row in selected.values():
        by_meet[row["meet_id"]].append(row)
    return dict(by_meet), names


def remote_meets(official_names: set[tuple]) -> tuple[dict[str, list[dict]], dict[str, int]]:
    paths = sorted(path for path in REMOTE.rglob("*") if path.is_file() and path.suffix.lower() == ".hy3")
    digests = set()
    candidates: dict[tuple, tuple[str, list[dict]]] = {}
    metrics = {"copied_files": len(paths), "duplicate_file_bytes": 0, "unparseable_files": 0,
               "official_meet_overlaps": 0, "duplicate_logical_meets": 0, "new_meets": 0,
               "validated_new_200_races": 0}
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in digests:
            metrics["duplicate_file_bytes"] += 1
            continue
        digests.add(digest)
        try:
            meet = parse_hy3(path).meet
        except ValueError:
            metrics["unparseable_files"] += 1
            continue
        course = as_text(meet.course)
        year = meet.start_date.year if meet.start_date else None
        if course not in {"Y", "L"} or year is None:
            metrics["unparseable_files"] += 1
            continue
        logical_key = (year, course, normalized_meet_name(meet.name or ""))
        if logical_key in official_names:
            metrics["official_meet_overlaps"] += 1
            continue
        swimmer_ids = {id(swimmer): f"{digest[:16]}:{index}" for index, swimmer in enumerate(meet.swimmers.values())}
        selected: dict[tuple, tuple[tuple, dict]] = {}
        for event in meet.events.values():
            stroke = STROKES.get(as_text(event.stroke))
            if event.relay or int(event.distance) != 200 or stroke is None:
                continue
            for entry in event.entries:
                if entry.relay or len(entry.swimmers) != 1:
                    continue
                swimmer = next(iter(entry.swimmers.values()))
                team = meet.teams.get(swimmer.team_code)
                if ((getattr(team, "region", "") or "").strip().upper() != "IL" or
                        not swimmer.age or not 8 <= int(swimmer.age) <= 19):
                    continue
                sex = as_text(swimmer.gender).upper()
                swimmer_id = swimmer_ids.get(id(swimmer))
                if sex not in {"M", "F"} or swimmer_id is None:
                    continue
                for round_name in ("prelim", "finals"):
                    value = getattr(entry, f"{round_name}_time")
                    result_course = as_text(getattr(entry, f"{round_name}_course"))
                    if (value is None or value <= 0 or
                            getattr(entry, f"{round_name}_dq_info") is not None or result_course != course):
                        continue
                    _, _, _, _, splits = result_details(entry, round_name)
                    quarters = validated_200_quarters({
                        "distance": "200", "course": course,
                        "time_seconds": str(value), "split_times_seconds": splits,
                    })
                    if quarters is None:
                        continue
                    row = {
                        "meet_id": f"copied:{digest[:16]}", "year": year,
                        "season": season_from_month(meet.start_date.month),
                        "course": course, "meet_class": meet_class(meet.name or ""),
                        "swimmer_id": swimmer_id, "stroke": stroke, "sex": sex,
                        "age": int(swimmer.age), "time": float(value),
                        "quarters": quarters, "round": round_name,
                    }
                    choose(selected, (swimmer_id, stroke), row)
        rows = [row for _, row in selected.values()]
        if logical_key in candidates:
            metrics["duplicate_logical_meets"] += 1
        if logical_key not in candidates or len(rows) > len(candidates[logical_key][1]):
            candidates[logical_key] = (digest, rows)
    by_meet = {f"copied:{digest[:16]}": rows for digest, rows in candidates.values() if rows}
    metrics["new_meets"] = len(by_meet)
    metrics["validated_new_200_races"] = sum(map(len, by_meet.values()))
    return by_meet, metrics


def analysis_cells(meets: dict[str, list[dict]], cell_scope: str) -> list[list[dict]]:
    if cell_scope == "within_meet":
        return [cell for rows in meets.values() for cell in age_cells(rows).values()]
    if cell_scope != "season_class":
        raise ValueError(cell_scope)
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for rows in meets.values():
        for row in rows:
            key = (row["year"], row["season"], row["course"], row["meet_class"],
                   row["stroke"], row["sex"], row["age"])
            grouped[key].append(row)
    return [group for group in grouped.values() if len(group) >= MIN_CELL_SWIMMERS]


def summaries(meets: dict[str, list[dict]]) -> list[dict]:
    groups: dict[tuple, list[list[dict]]] = defaultdict(list)
    for cell_scope in ("season_class", "within_meet"):
        for cell in analysis_cells(meets, cell_scope):
            first = cell[0]
            year, course, stroke, category = first["year"], first["course"], first["stroke"], first["meet_class"]
            for key in ((cell_scope + "_all_years", "All", course, "all_meets", stroke),
                        (cell_scope + "_by_year", str(year), course, "all_meets", stroke),
                        (cell_scope + "_by_class", "All", course, category, stroke)):
                groups[key].append(cell)
    output = []
    for (scope, year, course, category, stroke), cells in sorted(groups.items()):
        output.append({
            "scope": scope, "year": year, "course": course, "meet_class": category,
            "stroke": stroke, "eligible_meets": len({row["meet_id"] for cell in cells for row in cell}),
            "eligible_cells": len(cells), "eligible_swimmer_events": sum(map(len, cells)),
            "all_four_rank_r": round(pooled_rank_correlation(cells, "all_four"), 3),
            "last_three_rank_r": round(pooled_rank_correlation(cells, "last_three"), 3),
        })
    return output


def report(rows: list[dict], metrics: dict[str, int]) -> str:
    lines = [
        "# Broad 200-split evenness audit",
        "",
        "This rerun uses all currently copied, parseable HY3 results with a valid four-50 split sequence for Illinois swimmers ages 8–19. It combines the earlier official Illinois collection with additional **read-only copies** from the user's remote `swimresults` folder. No remote source was modified. Raw copied files contain identifying information and remain under the git-ignored, owner-only `data/remote_hy3/source_copies/` directory; this report contains aggregates only.",
        "",
        f"Of {metrics['copied_files']} copied HY3 files, {metrics['duplicate_file_bytes']} are byte-for-byte duplicates and {metrics['unparseable_files']} unique files were not parseable HY3. {metrics['official_meet_overlaps']} unique files overlap existing official meets; {metrics['new_meets']} distinct new meets contributed {metrics['validated_new_200_races']:,} selected, validated 200 swims. Repeated swimmer-events within a meet use a valid prelim if present, otherwise their fastest valid timed swim. Identical official/remote meets are counted once.",
        "",
        "The primary analysis ranks swimmers **within season, meet class, exact age, meet sex, stroke, and course** (minimum 16 swimmers per cell), pooling regional sites only within the same season and class. A stricter within-meet analysis is shown separately. A positive correlation means slower swims tend to have more uneven 50s. It is descriptive, not an effect of changing pacing. Splits 2–4 omit the start-affected first 50.",
        "",
        "| Course | Stroke | Eligible meets | Swimmer-events | All four splits r | Splits 2–4 r |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for course in ("Y", "L"):
        for stroke in ("free", "back", "breast", "fly"):
            row = next((row for row in rows if row["scope"] == "season_class_all_years" and row["course"] == course and row["stroke"] == stroke), None)
            if row:
                lines.append(f"| {course} | {stroke} | {row['eligible_meets']} | {row['eligible_swimmer_events']:,} | {row['all_four_rank_r']:+.3f} | {row['last_three_rank_r']:+.3f} |")
    lines.extend([
        "",
        "## By meet class",
        "",
        "The categories are descriptive name-based labels; 'other' includes invitational, YMCA, zone, and national-level meets. Pool course is still not randomized, so comparing the yard and meter columns cannot identify a turn effect.",
        "",
        "| Course | Meet class | Stroke | Eligible meets | Swimmer-events | All four r | Splits 2–4 r |",
        "|---|---|---|---:|---:|---:|---:|",
    ])
    for course in ("Y", "L"):
        for category in ("regional", "illinois_championship", "other_meet"):
            for stroke in ("free", "back", "breast", "fly"):
                row = next((row for row in rows if row["scope"] == "season_class_by_class" and row["course"] == course and row["meet_class"] == category and row["stroke"] == stroke), None)
                if row:
                    lines.append(f"| {course} | {category} | {stroke} | {row['eligible_meets']} | {row['eligible_swimmer_events']:,} | {row['all_four_rank_r']:+.3f} | {row['last_three_rank_r']:+.3f} |")
    lines.extend([
        "",
        "## Stricter within-meet check",
        "",
        "This uses only age/sex/stroke cells with at least 16 swimmers at a *single* meet. It controls meet site more tightly but discards many smaller regional fields, especially butterfly.",
        "",
        "| Course | Stroke | Swimmer-events | All four r | Splits 2–4 r |",
        "|---|---|---:|---:|---:|",
    ])
    for course in ("Y", "L"):
        for stroke in ("free", "back", "breast", "fly"):
            row = next((row for row in rows if row["scope"] == "within_meet_all_years" and row["course"] == course and row["stroke"] == stroke), None)
            if row:
                lines.append(f"| {course} | {stroke} | {row['eligible_swimmer_events']:,} | {row['all_four_rank_r']:+.3f} | {row['last_three_rank_r']:+.3f} |")
    lines.extend([
        "",
        "The [aggregate CSV](evenness_200_broad.csv) includes per-year results for both matching schemes; the [permutation significance report](evenness_200_significance.md) tests the correlations. This broad analysis intentionally does not attach swimmer-level records to the public report. Repeated swimmers across meets/years and unequal meet mix mean the pooled coefficients are descriptive, without independence-based confidence intervals. The remote copy includes many duplicate files and several meets not represented in the earlier 2026-only study; course, meet tier, and time period remain correlated, so this still cannot prove a causal explanation for yard–meter differences. One copied ZIP contains an MDB backup rather than a HY3 result file; it was not parsed and could contain additional results.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    official, official_names = official_meets()
    remote, metrics = remote_meets(official_names)
    overlap = set(official) & set(remote)
    if overlap:
        raise ValueError("Meet IDs unexpectedly overlap")
    rows = summaries({**official, **remote})
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "evenness_200_broad.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "evenness_200_broad.md").write_text(report(rows, metrics))
    print(f"Audited {len(official)} official and {len(remote)} new copied meets; wrote aggregate report")


if __name__ == "__main__":
    main()
