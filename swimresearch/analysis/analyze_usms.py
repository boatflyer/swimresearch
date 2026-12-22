"""Analyze age-stratified USMS four-stroke data."""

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
from swimresearch.analysis.analyze_ranked_strokes import ROOT, STROKES as RANKED_STROKE_CODES, read_csv, write_csv


DATA = ROOT / "data/usms"
OUT = ROOT / "output/usms"
STROKES = tuple(RANKED_STROKE_CODES.values())
AGE_GROUPS = tuple(
    {"id": index + 1, "label": f"{low}-{low + 6 if low == 18 else low + 4}", "low": low, "high": low + 6 if low == 18 else low + 4}
    for index, low in enumerate((18, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105))
)
PAIRS = list(combinations(STROKES, 2))
LABELS = {"free": "Free", "back": "Back", "breast": "Breast", "fly": "Fly"}


def load_wide(path: Path) -> tuple[list[dict], list[dict], list[dict]]:
    source = read_csv(path)
    if not source:
        raise ValueError("USMS input is empty.")
    records = {}
    for row in source:
        if row["course"] != "L" or row["distance"] != "100" or row["stroke"] not in STROKES:
            raise ValueError("USMS analysis requires only 100 m LCM rows for the four strokes.")
        key = (row["gender"], row["age_group_id"], row["swimmer_id"])
        record = records.setdefault(key, {
            "gender": row["gender"], "age_group_id": row["age_group_id"],
            "age_group": row["age_group"], "swimmer_id": row["swimmer_id"],
            "_names": set(), "_implied_birth_years": [],
        })
        record["_names"].add(row["name"])
        record["_implied_birth_years"].append(int(row["year"]) - int(row["age"]))
        stroke = row["stroke"]
        if stroke in record:
            raise ValueError("Duplicate USMS swimmer/age-group/stroke row.")
        record[stroke] = float(row["time_seconds"])
        record[f"{stroke}_age"] = int(row["age"])
        record[f"{stroke}_year"] = int(row["year"])
    output, conflicts = [], []
    for record in records.values():
        years = record.pop("_implied_birth_years")
        names = sorted(record.pop("_names"))
        if max(years) - min(years) > 2:
            conflicts.append({
                "gender": record["gender"], "age_group": record["age_group"],
                "swimmer_id": record["swimmer_id"], "display_names": " | ".join(names),
                "implied_birth_year_min": min(years), "implied_birth_year_max": max(years),
            })
            continue
        record["name"] = max(names, key=len)
        for stroke in STROKES:
            record.setdefault(stroke, "")
            record.setdefault(f"{stroke}_age", "")
            record.setdefault(f"{stroke}_year", "")
        output.append(record)
    return source, sorted(output, key=lambda row: (row["gender"], int(row["age_group_id"]), row["swimmer_id"])), conflicts


def age_group_correlations(wide: list[dict], replicates: int) -> list[dict]:
    rng = np.random.default_rng(20260925)
    output = []
    for gender in ("M", "F"):
        for group in AGE_GROUPS:
            cohort = [row for row in wide if row["gender"] == gender and int(row["age_group_id"]) == group["id"]]
            complete = [row for row in cohort if all(row[stroke] != "" for stroke in STROKES)]
            for policy in ("pairwise", "complete", "age_within1_and_year_within3"):
                candidates = complete if policy == "complete" else cohort
                for a, b in PAIRS:
                    matched = [row for row in candidates if row[a] != "" and row[b] != ""]
                    if policy == "age_within1_and_year_within3":
                        matched = [
                            row for row in matched
                            if abs(row[f"{a}_age"] - row[f"{b}_age"]) <= 1
                            and abs(row[f"{a}_year"] - row[f"{b}_year"]) <= 3
                        ]
                    output.append({
                        "gender": gender,
                        "age_group": group["label"],
                        "age_low": group["low"],
                        "age_high": group["high"],
                        "missing_policy": policy,
                        "stroke_a": a,
                        "stroke_b": b,
                        "cohort_n": len(cohort),
                        "paired_n": len(matched),
                        **estimates(
                            [row[a] for row in matched],
                            [row[b] for row in matched],
                            rng,
                            replicates if policy != "age_within1_and_year_within3" else 0,
                        ),
                    })
    return output


def centered(values: list[float], groups: list[str]) -> np.ndarray:
    values = np.log(np.asarray(values, dtype=float))
    result = values.copy()
    for group in set(groups):
        indices = np.asarray([value == group for value in groups])
        result[indices] -= result[indices].mean()
    return result


def adult_correlations(wide: list[dict], replicates: int) -> list[dict]:
    rng = np.random.default_rng(20260925)
    output = []
    for gender in ("M", "F"):
        cohort = [row for row in wide if row["gender"] == gender]
        for a, b in PAIRS:
            matched = [row for row in cohort if row[a] != "" and row[b] != ""]
            for policy in ("raw_across_ages", "exact_age_centered", "exact_age_centered_and_near_contemporary"):
                selected = matched
                if policy == "exact_age_centered_and_near_contemporary":
                    selected = [
                        row for row in matched
                        if abs(row[f"{a}_age"] - row[f"{b}_age"]) <= 1
                        and abs(row[f"{a}_year"] - row[f"{b}_year"]) <= 3
                    ]
                x = [row[a] for row in selected]
                y = [row[b] for row in selected]
                if policy != "raw_across_ages" and selected:
                    x = centered(x, [str(row[f"{a}_age"]) for row in selected])
                    y = centered(y, [str(row[f"{b}_age"]) for row in selected])
                output.append({
                    "gender": gender,
                    "population": "USMS adults 18-109",
                    "adjustment": policy,
                    "stroke_a": a,
                    "stroke_b": b,
                    "paired_swimmer_age_groups": len(selected),
                    "unique_swimmers": len({row["swimmer_id"] for row in selected}),
                    **estimates(x, y, rng, replicates),
                })
    return output


def plot_age_groups(rows: list[dict], output: Path = OUT) -> None:
    pair_labels = {(a, b): f"{LABELS[a]} / {LABELS[b]}" for a, b in PAIRS}
    colors = plt.cm.tab10(np.linspace(0, 1, len(PAIRS)))
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True, layout="constrained")
    labels = [group["label"] for group in AGE_GROUPS]
    for ax, gender in zip(axes, ("M", "F")):
        selected = [row for row in rows if row["gender"] == gender and row["missing_policy"] == "pairwise"]
        for color, pair in zip(colors, PAIRS):
            lookup = {(row["age_group"]): row for row in selected if (row["stroke_a"], row["stroke_b"]) == pair}
            values = [lookup[label]["spearman_rho"] if label in lookup and lookup[label]["paired_n"] >= 20 else None for label in labels]
            ax.plot(range(len(labels)), values, marker="o", linewidth=1.5, markersize=4, color=color, label=pair_labels[pair])
        ax.axhline(0, color="#999", linewidth=1)
        ax.set_ylim(-0.15, 1.0)
        ax.set_ylabel("Spearman rho")
        ax.set_title("Men" if gender == "M" else "Women")
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(ncol=3, fontsize=9, loc="lower left")
    axes[-1].set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axes[-1].set_xlabel("USMS age group")
    fig.suptitle("Relationship among 100 m LCM stroke bests by age group")
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "correlations_by_age.png", dpi=180, bbox_inches="tight")
    fig.savefig(output / "correlations_by_age.svg", bbox_inches="tight")
    plt.close(fig)


def fmt(value) -> str:
    return "—" if value is None else f"{float(value):.2f}"


def build_report(source: list[dict], wide: list[dict], adult: list[dict], age_rows: list[dict], collection: dict, identity_conflicts: list[dict], input_path: Path = DATA / "times.csv") -> str:
    people = len({row["swimmer_id"] for row in source})
    units = len(wide)
    lines = [
        "# USMS adult four-stroke study",
        "",
        "**Outcome:** this rerun uses actual recorded 100 m long-course meet times across the full observed ability range, stratified by sex and five-year age group. It does not select the top N.",
        "",
        f"The source snapshot contains **{len(source):,} event bests**, **{people:,} distinct swimmers**, and **{units:,} swimmer-age-group units**. Observed ages span {min(int(row['age']) for row in source)}-{max(int(row['age']) for row in source)}; the official query grid extends through 105-109, with empty upper-age event cells retained in the audit tables. Snapshot: {collection['completed_at']}.",
        "",
        "## Adult-wide correlations",
        "",
        "The headline estimates center each stroke's log times within exact displayed age before correlation, removing the large between-age speed difference. A swimmer can contribute in more than one age group, so these are descriptive coefficients; the ordinary bootstrap intervals do not fully account for repeated swimmers across decades.",
        "",
        "| Sex | Pair | Swimmer-age groups | Unique swimmers | Exact-age-centered Pearson | Spearman | 95% bootstrap interval | Near-contemporary rho (n) |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for row in adult:
        if row["adjustment"] == "exact_age_centered":
            near = next(value for value in adult if value["gender"] == row["gender"] and value["stroke_a"] == row["stroke_a"] and value["stroke_b"] == row["stroke_b"] and value["adjustment"] == "exact_age_centered_and_near_contemporary")
            lines.append(
                f"| {row['gender']} | {row['stroke_a']} / {row['stroke_b']} | {row['paired_swimmer_age_groups']:,} | "
                f"{row['unique_swimmers']:,} | {fmt(row['pearson_r'])} | {fmt(row['spearman_rho'])} | "
                f"{fmt(row['spearman_low'])} to {fmt(row['spearman_high'])} | {fmt(near['spearman_rho'])} ({near['paired_swimmer_age_groups']:,}) |"
            )
    lines.extend([
        "",
        "![Correlations by age group](correlations_by_age.png)",
        "",
        "The figure suppresses age-group/pair points with fewer than 20 matched swimmers; the CSV retains their estimates and sample sizes for audit.",
        "",
        "## Sensitivity and limitations",
        "",
        "- `age_group_correlations.csv` reports every sex × age-group × stroke-pair estimate, both pairwise and complete-case, plus a sensitivity analysis requiring the two bests to be within one year of age and three calendar years of each other.",
        "- `adult_correlations.csv` includes raw correlations across ages. Those are expected to be inflated because aging slows all strokes; use the exact-age-centered rows instead.",
        "- These are USMS participants, not a random sample of the population. Coverage starts at age 18, uses the source's men/women categories, and is U.S.-centered with some recognized international meets.",
        "- Age bands are the official query groups. A small number of displayed ages sit one year across a band boundary because USMS course-specific governing-age rules and displayed meet ages can differ.",
        f"- {collection.get('excluded_age_mismatches', 0)} source rows whose displayed ages were more than one year outside their requested band were excluded as source-data anomalies.",
        f"- {len(identity_conflicts)} swimmer/age-group joins were excluded because the source ID's stroke rows implied birth years more than two years apart, consistent with a legacy ID collision or merge.",
        "- A best in one stroke may have been achieved in a different meet or year from another best. The near-contemporary sensitivity reduces, but does not eliminate, training-history effects.",
        "- Historical coverage combines the USMS Event Results Database with older Top 10 records, so early decades are less complete than recent ones.",
        "",
        "## Reproducibility",
        "",
        f"Input SHA-256: `{hashlib.sha256(input_path.read_bytes()).hexdigest()}`",
        "",
        "Source: [U.S. Masters Swimming All-Time Top Times](https://www.usms.org/comp/meets/alltime_top_times.php). The official interface provides one-time-per-swimmer filtering and CSV/Excel export.",
    ])
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA / "times.csv")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--bootstrap", type=int, default=500)
    args = parser.parse_args(argv)
    source, wide, identity_conflicts = load_wide(args.input)
    age_rows = age_group_correlations(wide, args.bootstrap)
    adult = adult_correlations(wide, args.bootstrap)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "swimmer_age_group_times.csv", list(wide[0]), wide)
    write_csv(args.output / "age_group_correlations.csv", list(age_rows[0]), age_rows)
    write_csv(args.output / "adult_correlations.csv", list(adult[0]), adult)
    if identity_conflicts:
        write_csv(args.output / "identity_conflicts.csv", list(identity_conflicts[0]), identity_conflicts)
    collection = json.loads((DATA / "collection.json").read_text())
    plot_age_groups(age_rows, args.output)
    (args.output / "report.md").write_text(build_report(source, wide, adult, age_rows, collection, identity_conflicts, args.input))
    (args.output / "manifest.json").write_text(json.dumps({
        "input": str(args.input.resolve()),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "output": str(args.output.resolve()),
        "bootstrap_replicates": args.bootstrap,
        "excluded_identity_conflicts": len(identity_conflicts),
        "scope": collection["scope"],
    }, indent=2))
    print(f"USMS analysis written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
