"""Analyze the same-meet youth LENEX four-stroke cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from swimresearch.analysis.analyze_world_aquatics import estimates
from swimresearch.analysis.analyze_usms import centered, fmt
from swimresearch.analysis.analyze_ranked_strokes import ROOT, STROKES, read_csv, write_csv


DATA = ROOT / "data/lenex_youth"
OUT = ROOT / "output/lenex_youth"
PAIRS = list(combinations(STROKES.values(), 2))


def analyze(rows: list[dict], replicates: int) -> tuple[list[dict], list[dict]]:
    wide = {}
    for row in rows:
        key = (row["gender"], row["swimmer_id"])
        record = wide.setdefault(key, {
            "gender": row["gender"], "swimmer_id": row["swimmer_id"],
            "age": int(row["age"]), "birth_year": int(row["birth_year"]),
        })
        if row["stroke"] in record:
            raise ValueError("Duplicate youth swimmer/stroke result.")
        record[row["stroke"]] = float(row["time_seconds"])
    records = list(wide.values())
    rng = np.random.default_rng(20260925)
    output = []
    for gender in ("M", "F"):
        cohort = [row for row in records if row["gender"] == gender]
        for a, b in PAIRS:
            matched = [row for row in cohort if a in row and b in row]
            for adjustment in ("raw", "age_centered"):
                x, y = [row[a] for row in matched], [row[b] for row in matched]
                if adjustment == "age_centered" and matched:
                    ages = [str(row["age"]) for row in matched]
                    x, y = centered(x, ages), centered(y, ages)
                output.append({
                    "gender": gender,
                    "adjustment": adjustment,
                    "stroke_a": a,
                    "stroke_b": b,
                    "paired_n": len(matched),
                    **estimates(x, y, rng, replicates),
                })
    return records, output


def report(rows: list[dict], wide: list[dict], correlations: list[dict], collection: dict, input_path: Path) -> str:
    lines = [
        "# Official same-meet youth four-stroke study",
        "",
        f"This cohort contains **{len(wide):,} swimmers aged {min(row['age'] for row in wide)}-{max(row['age'] for row in wide)}** from the electronically timed, official, long-course {collection['meet']} on {collection['meet_date']}. It contains {len(rows):,} valid individual 100 m results; {collection['complete_four_stroke_swimmers']} swimmers recorded all four strokes.",
        "",
        "All marks are actual results from the same meet. The coefficients below center log times within single-year ages before correlation, so they do not merely reflect older children swimming faster.",
        "",
        "| Sex | Pair | Swimmers with both | Age-centered Pearson | Spearman | 95% bootstrap interval |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in correlations:
        if row["adjustment"] == "age_centered":
            lines.append(f"| {row['gender']} | {row['stroke_a']} / {row['stroke_b']} | {row['paired_n']} | {fmt(row['pearson_r'])} | {fmt(row['spearman_rho'])} | {fmt(row['spearman_low'])} to {fmt(row['spearman_high'])} |")
    lines.extend([
        "",
        "## Limits",
        "",
        "This is one Slovak children’s meet, not a representative sample of all youth swimmers. Event choice is voluntary, so pairs involving butterfly are smaller and missingness reflects specialization as well as ability. Sex is the meet’s M/F field; race, ethnicity, income, and disability classification are not present.",
        "",
        f"Source file SHA-256: `{collection['source_sha256']}`  ",
        f"Normalized input SHA-256: `{hashlib.sha256(input_path.read_bytes()).hexdigest()}`  ",
        "Source: [Slovak federation meet page](https://www.swimapp.sk/tl/id=a0748424df2e5dfa8af726ef39718114).",
    ])
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA / "times.csv")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args(argv)
    rows = read_csv(args.input)
    wide, correlations = analyze(rows, args.bootstrap)
    collection = json.loads((DATA / "collection.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    fields = ["gender", "swimmer_id", "age", "birth_year", *STROKES.values()]
    write_csv(args.output / "swimmer_times.csv", fields, [{field: row.get(field, "") for field in fields} for row in wide])
    write_csv(args.output / "correlations.csv", list(correlations[0]), correlations)
    (args.output / "report.md").write_text(report(rows, wide, correlations, collection, args.input))
    print(f"Youth analysis written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
