"""Rank peer-relative progress and test persistence of paired-stroke strengths.

Only 100-yard short-course-yard races with known ages are compared. Individual
scores stay in the private, Git-ignored data directory; public output is
aggregated. Neither score estimates innate ability or training effects.
"""

from __future__ import annotations

from swimresearch.research_storage import open_table, digest as table_digest, stored

import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from swimresearch.analysis.analyze_adjusted_improvement import DATA, MIN_REFERENCE_SWIMMERS, OUT, STROKES, era


IMPROVEMENT_FIELDS = [
    "swimmer_id", "sex", "stroke", "early_year", "late_year", "year_gap",
    "early_age", "late_age", "early_seasons", "late_seasons", "evidence",
    "raw_percent_faster", "peer_relative_percent_faster", "rank_within_sex_stroke",
    "percentile_within_sex_stroke",
]
AFFINITY_FIELDS = [
    "swimmer_id", "sex", "stroke_a", "stroke_b", "early_year", "late_year",
    "early_seasons", "late_seasons", "early_advantage_sd", "late_advantage_sd",
]
SUMMARY_FIELDS = [
    "sex", "stroke", "ranked_swimmers", "multi_season_both_ends",
    "median_raw_percent_faster", "median_peer_relative_percent_faster",
]
PERSISTENCE_FIELDS = [
    "sex", "stroke_a", "stroke_b", "paired_swimmers", "spearman_rho",
    "bootstrap_low", "bootstrap_high", "same_advantage_side_percent",
]


def read_bests(path: Path) -> list[dict]:
    rows = []
    with open_table(path) as stream:
        for row in csv.DictReader(stream):
            if (row["course"] != "Y" or row["distance"] != "100"
                    or row["stroke"] not in STROKES or not row["age"]):
                continue
            age, year = int(row["age"]), int(row["year"])
            seconds = float(row["time_seconds"])
            if 8 <= age <= 20 and era(year) and math.isfinite(seconds) and seconds > 0:
                rows.append({
                    "swimmer_id": row["swimmer_id"], "sex": row["gender"],
                    "stroke": row["stroke"], "age": age, "year": year,
                    "period": era(year), "log_time": math.log(seconds),
                })
    return rows


def reference_stats(rows: list[dict], min_swimmers: int = MIN_REFERENCE_SWIMMERS) -> dict[tuple, tuple[float, float, int]]:
    # One best per swimmer in an age/period/stroke cell prevents repeat years
    # from giving that swimmer extra weight in the peer reference.
    per_person = {}
    for row in rows:
        key = (row["sex"], row["stroke"], row["age"], row["period"], row["swimmer_id"])
        per_person[key] = min(row["log_time"], per_person.get(key, math.inf))
    groups: dict[tuple, list[float]] = defaultdict(list)
    for (*cell, _), value in per_person.items():
        groups[tuple(cell)].append(value)
    references = {}
    for key, values in groups.items():
        if len(values) < min_swimmers:
            continue
        values = np.asarray(values, dtype=float)
        center = float(np.median(values))
        robust_sd = 1.4826 * float(np.median(np.abs(values - center)))
        # The floor avoids an unstable affinity z-score in near-identical cells.
        references[key] = center, max(robust_sd, 0.02), len(values)
    return references


def percent_gain(first_log_ratio: float, last_log_ratio: float) -> float:
    """Positive when a swimmer becomes faster relative to the peer reference."""
    return 100 * (1 - math.exp(last_log_ratio - first_log_ratio))


def period_value(observations: list[dict], field: str) -> float:
    return float(np.median([row[field] for row in observations]))


def rank_improvements(rows: list[dict], references: dict[tuple, tuple[float, float, int]]) -> tuple[list[dict], list[dict]]:
    histories: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        ref = references.get((row["sex"], row["stroke"], row["age"], row["period"]))
        if ref is None:
            continue
        histories[(row["swimmer_id"], row["sex"], row["stroke"])][row["period"]].append({
            **row, "log_ratio": row["log_time"] - ref[0],
        })

    ranked = []
    for (swimmer_id, sex, stroke), periods in histories.items():
        early, late = periods.get("early", []), periods.get("late", [])
        if not early or not late:
            continue
        early_year, late_year = period_value(early, "year"), period_value(late, "year")
        if late_year - early_year < 5:
            continue
        early_seasons = len({row["year"] for row in early})
        late_seasons = len({row["year"] for row in late})
        ranked.append({
            "swimmer_id": swimmer_id, "sex": sex, "stroke": stroke,
            "early_year": early_year, "late_year": late_year,
            "year_gap": round(late_year - early_year, 1),
            "early_age": period_value(early, "age"),
            "late_age": period_value(late, "age"),
            "early_seasons": early_seasons, "late_seasons": late_seasons,
            "evidence": "multi-season at both ends" if min(early_seasons, late_seasons) >= 2 else "single-season at one or both ends",
            "raw_percent_faster": round(percent_gain(period_value(early, "log_time"), period_value(late, "log_time")), 3),
            "peer_relative_percent_faster": round(percent_gain(period_value(early, "log_ratio"), period_value(late, "log_ratio")), 3),
        })

    by_group: dict[tuple, list[dict]] = defaultdict(list)
    for row in ranked:
        by_group[(row["sex"], row["stroke"])].append(row)
    summaries = []
    for sex in ("F", "M"):
        for stroke in STROKES:
            group = by_group.get((sex, stroke), [])
            if not group:
                continue
            group.sort(key=lambda row: (-row["peer_relative_percent_faster"], row["swimmer_id"]))
            for position, row in enumerate(group, start=1):
                row["rank_within_sex_stroke"] = position
                row["percentile_within_sex_stroke"] = round(100 * (len(group) - position) / max(len(group) - 1, 1), 1)
            summaries.append({
                "sex": sex, "stroke": stroke, "ranked_swimmers": len(group),
                "multi_season_both_ends": sum(row["evidence"] == "multi-season at both ends" for row in group),
                "median_raw_percent_faster": round(float(np.median([row["raw_percent_faster"] for row in group])), 2),
                "median_peer_relative_percent_faster": round(float(np.median([row["peer_relative_percent_faster"] for row in group])), 2),
            })
    ranked.sort(key=lambda row: (row["sex"], STROKES.index(row["stroke"]), row["rank_within_sex_stroke"]))
    return ranked, summaries


def affinity_pairs(rows: list[dict], references: dict[tuple, tuple[float, float, int]]) -> list[dict]:
    by_person_year: dict[tuple, dict[str, float]] = defaultdict(dict)
    for row in rows:
        ref = references.get((row["sex"], row["stroke"], row["age"], row["period"]))
        if ref is None:
            continue
        by_person_year[(row["swimmer_id"], row["sex"], row["year"], row["period"])][row["stroke"]] = (row["log_time"] - ref[0]) / ref[1]

    histories: dict[tuple, dict[str, list[tuple[int, float]]]] = defaultdict(lambda: defaultdict(list))
    for (swimmer_id, sex, year, period), strokes in by_person_year.items():
        for a, b in itertools.combinations(STROKES, 2):
            if a in strokes and b in strokes:
                # Positive advantage means stroke_a is stronger relative to peers.
                histories[(swimmer_id, sex, a, b)][period].append((year, strokes[b] - strokes[a]))

    paired = []
    for (swimmer_id, sex, a, b), periods in histories.items():
        early, late = periods.get("early", []), periods.get("late", [])
        if not early or not late:
            continue
        early_year, late_year = float(np.median([x[0] for x in early])), float(np.median([x[0] for x in late]))
        if late_year - early_year < 5:
            continue
        paired.append({
            "swimmer_id": swimmer_id, "sex": sex, "stroke_a": a, "stroke_b": b,
            "early_year": early_year, "late_year": late_year,
            "early_seasons": len(early), "late_seasons": len(late),
            "early_advantage_sd": round(float(np.median([x[1] for x in early])), 4),
            "late_advantage_sd": round(float(np.median([x[1] for x in late])), 4),
        })
    return sorted(paired, key=lambda row: (row["sex"], row["stroke_a"], row["stroke_b"], row["swimmer_id"]))


def summarize_persistence(pairs: list[dict], bootstrap_reps: int = 4000) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in pairs:
        groups[(row["sex"], row["stroke_a"], row["stroke_b"])].append(row)
    rng = np.random.default_rng(20260926)
    summary = []
    for sex in ("F", "M"):
        for a, b in itertools.combinations(STROKES, 2):
            group = groups.get((sex, a, b), [])
            if not group:
                continue
            early = np.asarray([row["early_advantage_sd"] for row in group])
            late = np.asarray([row["late_advantage_sd"] for row in group])
            rho = float(spearmanr(early, late).statistic) if len(group) >= 10 else math.nan
            boots = []
            if len(group) >= 10:
                for _ in range(bootstrap_reps):
                    indices = rng.integers(0, len(group), len(group))
                    value = float(spearmanr(early[indices], late[indices]).statistic)
                    if math.isfinite(value):
                        boots.append(value)
            low, high = np.quantile(boots, [0.025, 0.975]) if boots else (math.nan, math.nan)
            summary.append({
                "sex": sex, "stroke_a": a, "stroke_b": b,
                "paired_swimmers": len(group),
                "spearman_rho": round(rho, 3) if math.isfinite(rho) else "",
                "bootstrap_low": round(float(low), 3) if math.isfinite(low) else "",
                "bootstrap_high": round(float(high), 3) if math.isfinite(high) else "",
                "same_advantage_side_percent": round(100 * float(np.mean(early * late > 0)), 1) if len(group) >= 10 else "",
            })
    return summary


def write_csv(path: Path, fields: list[str], rows: list[dict], private: bool = False) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    if private:
        path.chmod(0o600)


def report(improvement: list[dict], persistence: list[dict], ranked: list[dict], affinities: list[dict], refs: dict) -> str:
    people = len({row["swimmer_id"] for row in ranked})
    affinity_people = len({row["swimmer_id"] for row in affinities})
    evaluable = [row for row in persistence if row["bootstrap_low"] != ""]
    clear_direction = sum(row["bootstrap_low"] > 0 or row["bootstrap_high"] < 0 for row in evaluable)
    lines = [
        "# Long-span improvement ranks and stroke preference",
        "",
        f"Among 100-yard short-course-yard swims, {people} swimmers had at least one same-stroke comparison across early (2018–2020) and late (2024–2026) periods with median year separation of at least five years and an age/sex/stroke/period peer reference of at least 30 distinct swimmers. Individual pseudonymous ranks are private in `data/longitudinal/ranked_improvements.csv`; this report contains aggregates only.",
        "",
        "## Improvement relative to peers",
        "",
        "We take one annual best per swimmer, year, and stroke. For each period, we take the median of that swimmer's log(time / peer median) across available seasons. The improvement score converts the early-to-late change in that ratio back to a percentage; positive means gaining ground on same-age, same-sex, same-stroke peers in the corresponding period. Ranks and percentiles are within sex and stroke only, not across strokes. A single season at either end gets a weaker-evidence label; nearby ranks should not be treated as distinct ability levels.",
        "",
        "| Sex | Stroke | Ranked swimmers | Multi-season at both ends | Median raw faster | Median peer-relative faster |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in improvement:
        lines.append(
            f"| {row['sex']} | {row['stroke']} | {row['ranked_swimmers']} | {row['multi_season_both_ends']} | "
            f"{row['median_raw_percent_faster']:.1f}% | {row['median_peer_relative_percent_faster']:.1f}% |"
        )
    lines.extend([
        "",
        "## Does a two-stroke advantage persist?",
        "",
        f"For {affinity_people} swimmers, at least one pair of strokes was recorded in the same year at both ends of a five-year-or-longer gap. Each 100-yard time is converted to a robust, age/sex/stroke/period peer score (lower is better). The two scores are subtracted: positive means stroke A is relatively stronger than stroke B. Spearman rho compares swimmers' **early and late rankings of that advantage**, not rankings of raw times. We omit correlations below 10 swimmers. Bootstrap intervals resample swimmers within each pair; a wide interval means the ordering is uncertain. One swimmer can appear in more than one pair, so rows are not independent of one another.",
        "",
        "| Sex | Stroke A vs B | Swimmers | Spearman rho | Bootstrap 95% interval | Same advantage side |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in persistence:
        interval = f"{row['bootstrap_low']:.2f} to {row['bootstrap_high']:.2f}" if row["bootstrap_low"] != "" else "too few"
        rho = f"{row['spearman_rho']:.2f}" if row["spearman_rho"] != "" else "—"
        same_side = f"{row['same_advantage_side_percent']:.0f}%" if row["same_advantage_side_percent"] != "" else "too few"
        lines.append(
            f"| {row['sex']} | {row['stroke_a']} vs {row['stroke_b']} | {row['paired_swimmers']} | "
            f"{rho} | {interval} | {same_side} |"
        )
    lines.extend([
        "",
        f"Of {len(evaluable)} stroke-pair/sex comparisons with at least 10 swimmers, {clear_direction} had a bootstrap interval entirely on one side of zero. This dataset does not establish a persistent stroke preference across the multi-year gap.",
        "",
        f"Peer references: {len(refs)} age/sex/stroke/period cells. The reference is drawn from observed meet participants and includes the scored swimmer when applicable. Older and newer sources differ in meet type and race opportunities; event selection and continued participation are nonrandom. Most improvement ranks have only one season at an endpoint. These scores are descriptive, not estimates of biological maturity, innate stroke ability, or a training effect. We do not correlate early stroke advantage with a change score that reuses the same early swim, because that would invite mathematical coupling and regression to the mean.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    rows = read_bests(DATA / "annual_bests.csv")
    references = reference_stats(rows)
    ranked, improvement = rank_improvements(rows, references)
    affinities = affinity_pairs(rows, references)
    persistence = summarize_persistence(affinities)
    DATA.mkdir(parents=True, exist_ok=True, mode=0o700)
    DATA.chmod(0o700)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(DATA / "ranked_improvements.csv", IMPROVEMENT_FIELDS, ranked, private=True)
    write_csv(DATA / "stroke_affinity_pairs.csv", AFFINITY_FIELDS, affinities, private=True)
    write_csv(OUT / "ranked_improvement_summary.csv", SUMMARY_FIELDS, improvement)
    write_csv(OUT / "stroke_affinity_summary.csv", PERSISTENCE_FIELDS, persistence)
    (OUT / "stroke_trends.md").write_text(report(improvement, persistence, ranked, affinities, references))
    print(f"Ranked {len(ranked)} swimmer-event histories and tested {len(affinities)} swimmer-stroke pairs")


if __name__ == "__main__":
    main()
