"""Exploratory age- and era-relative progress in long-span 100-yard swims.

This is a descriptive comparison against observed meet participants, not a
biological maturity correction or an estimate of training effects.
"""

from __future__ import annotations

from swimresearch.research_storage import open_table, digest as table_digest, stored

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from swimresearch.research_storage import ROOT


DATA = ROOT / "data/longitudinal"
OUT = ROOT / "output/illinois_longitudinal"
STROKES = ("free", "back", "breast", "fly")
MIN_REFERENCE_SWIMMERS = 30


def era(year: int) -> str | None:
    if year <= 2020:
        return "early"
    if year >= 2024:
        return "late"
    return None


def reference_medians(path: Path) -> tuple[dict[tuple, float], dict[tuple, int]]:
    # One best per person in each age/era bin keeps a two-season swimmer from
    # receiving twice the reference weight at the same displayed age.
    per_person: dict[tuple, float] = {}
    with open_table(path) as stream:
        for row in csv.DictReader(stream):
            if row["course"] != "Y" or row["distance"] != "100" or not row["age"]:
                continue
            age, period = int(row["age"]), era(int(row["year"]))
            if period is None or not 8 <= age <= 20:
                continue
            key = (row["gender"], row["stroke"], age, period, row["swimmer_id"])
            seconds = float(row["time_seconds"])
            per_person[key] = min(seconds, per_person.get(key, seconds))

    groups: dict[tuple, list[float]] = defaultdict(list)
    for (sex, stroke, age, period, _), seconds in per_person.items():
        groups[(sex, stroke, age, period)].append(seconds)
    counts = {key: len(values) for key, values in groups.items()}
    medians = {
        key: float(np.median(values)) for key, values in groups.items()
        if counts[key] >= MIN_REFERENCE_SWIMMERS
    }
    return medians, counts


def adjusted_pairs(path: Path, references: dict[tuple, float]) -> dict[tuple, list[tuple[float, float]]]:
    grouped: dict[tuple, list[tuple[float, float]]] = defaultdict(list)
    with open_table(path) as stream:
        for row in csv.DictReader(stream):
            if (row["scope"] != "enriched" or row["course"] != "Y" or row["distance"] != "100"
                    or not row["first_age"] or not row["last_age"]
                    or era(int(row["first_year"])) != "early"
                    or era(int(row["last_year"])) != "late"):
                continue
            sex, stroke = row["gender"], row["stroke"]
            early = references.get((sex, stroke, int(row["first_age"]), "early"))
            late = references.get((sex, stroke, int(row["last_age"]), "late"))
            if early is None or late is None:
                continue
            first, last = float(row["first_time_seconds"]), float(row["last_time_seconds"])
            raw = 100 * (1 - last / first)
            peer_relative = 100 * (1 - (last / late) / (first / early))
            grouped[(sex, stroke)].append((raw, peer_relative))
    return grouped


def stroke_coverage(path: Path) -> tuple[int, int]:
    histories: dict[str, dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
    with open_table(path) as stream:
        for row in csv.DictReader(stream):
            if row["course"] == "Y" and row["distance"] == "100" and row["stroke"] in STROKES:
                histories[row["swimmer_id"]][int(row["year"])].add(row["stroke"])
    two_strokes = four_strokes = 0
    for history in histories.values():
        years = sorted(history)
        overlaps = [len(history[first] & history[last]) for first in years for last in years if last - first >= 5]
        two_strokes += any(size >= 2 for size in overlaps)
        four_strokes += any(size == 4 for size in overlaps)
    return two_strokes, four_strokes


def summarize(pairs: dict[tuple, list[tuple[float, float]]]) -> list[dict]:
    rng = np.random.default_rng(20260926)
    rows = []
    for sex in ("F", "M"):
        for stroke in STROKES:
            observations = pairs.get((sex, stroke), [])
            if not observations:
                continue
            raw, adjusted = np.asarray(observations, dtype=float).T
            boot = np.median(rng.choice(adjusted, size=(4000, len(adjusted)), replace=True), axis=1)
            low, high = np.quantile(boot, (0.025, 0.975))
            rows.append({
                "sex": sex, "stroke": stroke, "paired_swimmers": len(observations),
                "median_raw_percent_faster": round(float(np.median(raw)), 2),
                "median_peer_relative_percent_faster": round(float(np.median(adjusted)), 2),
                "peer_relative_ci_low": round(float(low), 2),
                "peer_relative_ci_high": round(float(high), 2),
            })
    return rows


def report(rows: list[dict], references: dict[tuple, float], coverage: tuple[int, int]) -> str:
    lines = [
        "# Exploratory age- and era-relative improvement",
        "",
        "For long-span 100-yard races, this compares each swimmer's first and last annual best with the median annual best of observed swimmers of the same meet sex, exact age, stroke, and course in the corresponding early (2018–2020) or late (2024–2026) period. Each reference cell has at least 30 distinct swimmers. Positive peer-relative change means the swimmer improved relative to those two age-and-period peer medians. These are descriptive bootstrap intervals, not causal confidence intervals.",
        "",
        "| Sex | Stroke | Swimmers | Raw median faster | Peer-relative median faster | Bootstrap 95% interval |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['sex']} | {row['stroke']} | {row['paired_swimmers']} | "
            f"{row['median_raw_percent_faster']:.1f}% | {row['median_peer_relative_percent_faster']:.1f}% | "
            f"{row['peer_relative_ci_low']:.1f}% to {row['peer_relative_ci_high']:.1f}% |"
        )
    lines.extend([
        "",
        "The calculation is `100 × [1 − (last_time / late_peer_median) / (first_time / early_peer_median)]`. It is an age-and-period peer comparison, **not** an adjustment for biological maturation: no height, puberty, training volume, coach, or technique measurements are available. Older data are mainly regional-championship results; newer data include other meet types and archived club histories. Survivorship, event choice, missing swims, and different opportunities to set a best can shift the reference medians. Comparing annual bests also favors swimmers with more recorded races.",
        "",
        f"There are {len(references)} age/sex/stroke/period reference cells meeting the 30-swimmer threshold. For stroke preference, only {coverage[0]} swimmers have the same two or more 100-yard strokes recorded at two years at least five years apart, and only {coverage[1]} has all four strokes at both times. A stroke-specific strength should therefore be analyzed as a within-year, within-course deviation from peer-normalized event times, with missing strokes kept missing. It would measure a *relative performance pattern*, not innate ability.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    references, _ = reference_medians(DATA / "annual_bests.csv")
    rows = summarize(adjusted_pairs(DATA / "matched_changes.csv", references))
    coverage = stroke_coverage(DATA / "annual_bests.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "adjusted_improvement.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "adjusted_improvement.md").write_text(report(rows, references, coverage))
    print(f"Wrote {len(rows)} age- and era-relative 100-yard summaries to {OUT}")


if __name__ == "__main__":
    main()
