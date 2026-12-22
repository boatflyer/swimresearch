"""Analyze stroke correlations from local rankings and race times."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from uuid import UUID

from swimresearch.research_storage import ROOT, digest, iter_rows, replace_table, stored


STROKES = {"1": "free", "2": "back", "3": "breast", "4": "fly"}
RANK_FIELDS = ["swimmer_id", "name", "gender", "stroke", "rank", "course", "distance", "season_id", "population", "source_url"]
TIME_FIELDS = ["swimmer_id", "gender", "stroke", "course", "distance", "season_id", "time_seconds", "time_text", "date", "source_url"]


def output_path(value: str | Path) -> Path:
    path = Path(value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Write paths must be inside research/.")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_csv(path: str | Path, fields: list[str], rows: list[dict]) -> None:
    target = output_path(path)
    if target.is_relative_to(ROOT / "data") and target.suffix == ".csv":
        replace_table(target, fields, rows)
        return
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)


def read_csv(path: str | Path) -> list[dict]:
    return list(iter_rows(path))


def normalize_swimmer_id(value):
    text = str(value)
    if text.startswith("wa:"):
        return "wa:" + str(UUID(text[3:]))
    result = int(text)
    if result < 1:
        raise ValueError("Swimmer IDs must be positive or namespaced World Aquatics UUIDs.")
    return result


def load_rankings(paths: list[str]) -> list[dict]:
    rows = [row for path in paths for row in read_csv(path)]
    if not rows:
        raise ValueError("Empty rankings.")
    seen = set()
    genders = {}
    for row in rows:
        if not set(RANK_FIELDS).issubset(row):
            raise ValueError(f"Rankings require columns: {', '.join(RANK_FIELDS)}")
        row["swimmer_id"] = normalize_swimmer_id(row["swimmer_id"])
        for field in ("rank", "distance"):
            row[field] = int(row[field])
            if row[field] < 1:
                raise ValueError(f"{field} must be positive.")
        if row["stroke"] not in STROKES.values() or row["gender"] not in {"M", "F"} or row["course"] not in {"Y", "S", "L"}:
            raise ValueError("Invalid stroke, gender, or course in rankings.")
        if row["season_id"] != "all" and (not row["season_id"].isdigit() or int(row["season_id"]) < 1):
            raise ValueError("season_id must be 'all' or a positive Swimcloud season ID.")
        if not row["population"].strip() or not row["source_url"].strip():
            raise ValueError("Population and ranking source_url are required.")
        key = (row["gender"], row["stroke"], row["swimmer_id"])
        if key in seen:
            raise ValueError("Duplicate swimmer within a stroke ranking.")
        seen.add(key)
        previous = genders.setdefault(row["swimmer_id"], row["gender"])
        if previous != row["gender"]:
            raise ValueError("A swimmer ID has conflicting genders.")
    scopes = {(r["course"], r["distance"], r["season_id"], r["population"]) for r in rows}
    if len(scopes) != 1:
        raise ValueError("Each study must use a single course, distance, season, and population. Run separate studies for other scopes.")
    for gender in {r["gender"] for r in rows}:
        if {r["stroke"] for r in rows if r["gender"] == gender} != set(STROKES.values()):
            raise ValueError(f"Provide all four stroke rankings for {gender}.")
    return rows


def average_ranks(values: list[float]) -> list[float]:
    ordered = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[start]]:
            end += 1
        rank = (start + 1 + end) / 2
        for index in ordered[start:end]:
            ranks[index] = rank
        start = end
    return ranks


def correlation(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return statistics.correlation(x, y)


def analyze(args) -> None:
    rankings = load_rankings(args.rankings)
    scope = rankings[0]
    best = {}
    for row in read_csv(args.times):
        if not set(TIME_FIELDS).issubset(row):
            raise ValueError(f"Times require columns: {', '.join(TIME_FIELDS)}")
        if row["course"] != scope["course"] or int(row["distance"]) != scope["distance"]:
            continue
        if scope["season_id"] != "all" and row["season_id"] != scope["season_id"]:
            continue
        value = float(row["time_seconds"])
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Times must be finite, positive seconds.")
        if row["gender"] not in {"M", "F"} or row["stroke"] not in STROKES.values():
            raise ValueError("Invalid gender or stroke in times.")
        key = (row["gender"], normalize_swimmer_id(row["swimmer_id"]), row["stroke"])
        best[key] = min(value, best.get(key, math.inf))
    if not any((row["gender"], row["swimmer_id"], stroke) in best for row in rankings for stroke in STROKES.values()):
        raise ValueError("No times match the ranked swimmers and study scope; check IDs, gender, course, distance, and season.")
    pairs = []
    wide = []
    coverage = []
    for gender in sorted({r["gender"] for r in rankings}):
        for anchor in STROKES.values():
            available = [r for r in rankings if r["gender"] == gender and r["stroke"] == anchor]
            for top in sorted(set(args.top)):
                cohort = [r for r in available if r["rank"] <= top]
                if len(cohort) < top:
                    raise ValueError(f"{gender} {anchor}: only {len(cohort)} swimmers for top {top}; refusing an incomplete cohort.")
                records = [{"gender": gender, "anchor_stroke": anchor, "top_n": top, "swimmer_id": r["swimmer_id"], "name": r["name"], "anchor_rank": r["rank"], **{s: best.get((gender, r["swimmer_id"], s)) for s in STROKES.values()}} for r in cohort]
                wide.extend(records)
                complete = [r for r in records if all(r[s] is not None for s in STROKES.values())]
                coverage.append({"gender": gender, "anchor_stroke": anchor, "top_n": top, "cohort_n": len(cohort), "complete_n": len(complete), **{f"{s}_n": sum(r[s] is not None for r in records) for s in STROKES.values()}})
                eligible = getattr(args, "eligible_cohorts", None)
                if eligible is not None and (gender, anchor, top) not in eligible:
                    continue
                for method, selected in (("pairwise", records), ("complete", complete)):
                    for a, b in combinations(STROKES.values(), 2):
                        matched = [r for r in selected if r[a] is not None and r[b] is not None]
                        x, y = [r[a] for r in matched], [r[b] for r in matched]
                        pairs.append({"gender": gender, "anchor_stroke": anchor, "top_n": top, "missing_policy": method, "stroke_a": a, "stroke_b": b, "cohort_n": len(cohort), "paired_n": len(matched), "missing_n": len(cohort) - len(matched), "pearson_r": correlation(x, y), "spearman_rho": correlation(average_ranks(x), average_ranks(y))})
    destination = output_path(Path(args.output) / "report.md").parent
    for name, rows in (("correlations", pairs), ("swimmer_times", wide), ("coverage", coverage)):
        write_csv(destination / f"{name}.csv", list(rows[0]), rows)
    report = ["# Four-stroke correlation study", "", f"Population: {scope['population']}. Course: {scope['course']}. Distance: {scope['distance']}. Period / season: {scope['season_id']}.", "", "Each anchor stroke selects its own top N swimmers (including ties at rank N). Times are the best recorded within the selected scope. Genders remain separate. Positive coefficients mean faster swimmers in one stroke tend to be faster in the other.", "", "Pairwise estimates use all swimmers with both times. Complete estimates use the same swimmers with all four times. Missing values are never imputed. Coefficients are blank for fewer than three pairs or constant times.", "", "| Gender | Selected by | Top N | Missing policy | Strokes | Paired / cohort | Pearson | Spearman |", "|---|---|---:|---|---|---:|---:|---:|"]
    for row in pairs:
        pearson = "—" if row["pearson_r"] is None else f"{row['pearson_r']:.3f}"
        spearman = "—" if row["spearman_rho"] is None else f"{row['spearman_rho']:.3f}"
        report.append(f"| {row['gender']} | {row['anchor_stroke']} | {row['top_n']} | {row['missing_policy']} | {row['stroke_a']} / {row['stroke_b']} | {row['paired_n']} / {row['cohort_n']} | {pearson} | {spearman} |")
    report.extend(["", "## Interpretation limits", "", "Selection on an anchor stroke restricts the range of times and can alter correlations. Missing secondary strokes may reflect specialization. Cohorts and top-N samples overlap, so their estimates are not independent. Age differences can confound all-age comparisons. Lifetime bests may come from different ages and years. These descriptive correlations do not establish causation or represent all swimmers. This report does not perform significance tests.", ""])
    (destination / "report.md").write_text("\n".join(report))
    inputs = []
    for path in map(Path, [*args.rankings, args.times]):
        entry = {"path": str(path.resolve())}
        if stored(path):
            entry.update(sha256=digest(path), hash_kind="logical_table")
        else:
            entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        inputs.append(entry)
    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "scope": {k: scope[k] for k in ("course", "distance", "season_id", "population")},
        "top_n": sorted(set(args.top)),
        "inputs": inputs,
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Report: {destination / 'report.md'}")


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Must be positive.")
    return number


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rankings", nargs="+", required=True)
    parser.add_argument("--times", required=True)
    parser.add_argument("--top", nargs="+", type=positive, default=[100, 200])
    parser.add_argument("--output", default=str(ROOT / "output"))
    args = parser.parse_args(argv)
    try:
        analyze(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
