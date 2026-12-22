"""Analyze four-stroke correlations separately within each Illinois meet season."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from swimresearch.analysis.analyze_usms import centered, fmt
from swimresearch.analysis.analyze_world_aquatics import estimates
from swimresearch.illinois_results import DATA, STROKES
from swimresearch.analysis.analyze_ranked_strokes import ROOT, read_csv, write_csv


OUT = ROOT / "output/illinois_championships"
PAIRS = list(combinations(STROKES.values(), 2))


def build_wide(rows: list[dict]) -> list[dict]:
    """Select each swimmer's best 100 per stroke within season/course/sex."""
    best = {}
    for row in rows:
        if int(row["distance"]) != 100 or row["course"] not in {"Y", "L"}:
            continue
        series = row.get("series") or "2026-summer"
        key = (series, row["course"], row["gender"], row["swimmer_id"], row["stroke"])
        if key not in best or float(row["time_seconds"]) < float(best[key]["time_seconds"]):
            best[key] = row

    wide = {}
    for (series, course, gender, swimmer_id, stroke), row in best.items():
        key = (series, course, gender, swimmer_id)
        record = wide.setdefault(key, {
            "series": series, "course": course, "gender": gender,
            "swimmer_id": swimmer_id, "team_code": row["team_code"],
        })
        record[stroke] = float(row["time_seconds"])
        record[f"{stroke}_date"] = row["date"]
        record[f"{stroke}_age"] = int(row["age"])
    return sorted(wide.values(), key=lambda row: (row["series"], row["course"], row["gender"], row["swimmer_id"]))


def correlations(wide: list[dict], replicates: int) -> list[dict]:
    rng = np.random.default_rng(20260925)
    output = []
    series_names = sorted({row["series"] for row in wide})
    for series in series_names:
        for course in ("Y", "L"):
            for gender in ("M", "F"):
                cohort = [row for row in wide if row["series"] == series and row["course"] == course and row["gender"] == gender]
                if not cohort:
                    continue
                complete = [row for row in cohort if all(stroke in row for stroke in STROKES.values())]
                for policy, candidates in (("pairwise", cohort), ("complete", complete)):
                    for a, b in PAIRS:
                        matched = [row for row in candidates if a in row and b in row]
                        x = [row[a] for row in matched]
                        y = [row[b] for row in matched]
                        age_a = [str(row[f"{a}_age"]) for row in matched]
                        age_b = [str(row[f"{b}_age"]) for row in matched]
                        for adjustment in ("raw", "age_centered"):
                            ax, ay = x, y
                            if adjustment == "age_centered" and matched:
                                ax, ay = centered(x, age_a), centered(y, age_b)
                            output.append({
                                "series": series,
                                "course": course,
                                "gender": gender,
                                "missing_policy": policy,
                                "adjustment": adjustment,
                                "stroke_a": a,
                                "stroke_b": b,
                                "cohort_n": len(cohort),
                                "complete_n": len(complete),
                                "paired_n": len(matched),
                                **estimates(ax, ay, rng, replicates),
                            })
    return output


def report(wide: list[dict], estimates_rows: list[dict], collection: dict, input_path: Path) -> str:
    lines = [
        "# Illinois Swimming historical championship study",
        "",
        f"The normalized files contain **{collection['athlete_count']:,} distinct pseudonymous swimmers**, {collection['athlete_meet_observation_count']:,} meet-level swimmer observations, and {collection['individual_result_count']:,} individual results from {collection['archive_count']} source result files. The collection spans 2018–2026 and includes 2018 summer, 2018–2020 winter regional meets, a copied 2025 senior result, and the 2026 summer series. This is observed meet participation, not the complete registered LSC roster.",
        "",
        "Each swimmer contributes their fastest valid 100 result per stroke within a season, course, and meet sex. Seasons and courses are kept separate; they are not pooled into a single estimate. Age-centered estimates subtract mean log-time within each swimmer’s exact displayed age for that stroke before correlating the two strokes.",
        "",
        "## Pairwise correlations",
        "",
        "| Series | Course | Sex | Pair | Pairwise n | Age-centered Pearson | Spearman | 95% bootstrap interval |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for row in estimates_rows:
        if row["missing_policy"] == "pairwise" and row["adjustment"] == "age_centered":
            label = "SCY" if row["course"] == "Y" else "LCM"
            lines.append(
                f"| {row['series']} | {label} | {row['gender']} | {row['stroke_a']} / {row['stroke_b']} | {row['paired_n']} | "
                f"{fmt(row['pearson_r'])} | {fmt(row['spearman_rho'])} | {fmt(row['spearman_low'])} to {fmt(row['spearman_high'])} |"
            )
    lines.extend([
        "",
        "## 100-result coverage",
        "",
        "| Series | Course | Sex | Swimmers | All four strokes |",
        "|---|---|---|---:|---:|",
    ])
    scopes = sorted({(row["series"], row["course"], row["gender"]) for row in wide})
    for series, course, gender in scopes:
        cohort = [row for row in wide if row["series"] == series and row["course"] == course and row["gender"] == gender]
        complete = sum(all(stroke in row for stroke in STROKES.values()) for row in cohort)
        lines.append(f"| {series} | {'SCY' if course == 'Y' else 'LCM'} | {gender} | {len(cohort)} | {complete} |")
    lines.extend([
        "",
        "## Limits and available swimmer attributes",
        "",
        "Championship qualification, regional assignment, and event choice create selection and missing-data bias. Age and binary meet sex are available, and meet-specific age, team, class-year (where supplied), event age band, places, seed times, reaction times, and split times are retained in the normalized files. The downloaded HY3 sources provided no class-year values. They contain no race, ethnicity, socioeconomic status, or disability classification. The 2025 meet file was copied from the user's remote `swimresults` folder and parsed only from the research copy; that folder was not changed. Correlations are descriptive and do not establish causation.",
        "",
        f"Normalized input SHA-256: `{hashlib.sha256(input_path.read_bytes()).hexdigest()}`  ",
        "Sources: [Illinois Swimming previous championship meets](https://www.gomotionapp.com/team/ilslsc/page/events/previous-championship-meets) and [current championship meets](https://www.gomotionapp.com/team/ilslsc/page/events/championship-meets).",
    ])
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA / "times.csv")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args(argv)
    rows = read_csv(args.input)
    wide = build_wide(rows)
    result = correlations(wide, args.bootstrap)
    collection = json.loads((DATA / "collection.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    fields = [
        "series", "course", "gender", "swimmer_id", "team_code",
        *STROKES.values(), *[f"{stroke}_age" for stroke in STROKES.values()],
        *[f"{stroke}_date" for stroke in STROKES.values()],
    ]
    write_csv(args.output / "swimmer_times.csv", fields, [{field: row.get(field, "") for field in fields} for row in wide])
    write_csv(args.output / "correlations.csv", list(result[0]), result)
    (args.output / "report.md").write_text(report(wide, result, collection, args.input))
    manifest = {
        "created_at": collection["created_at"],
        "input": str(args.input.resolve()),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "bootstrap_replicates": args.bootstrap,
        "series": sorted({row["series"] for row in wide}),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Illinois analysis written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
