"""Within-meet stroke/evenness associations in the expanded Illinois exports.

Writes aggregates only. Inference uses stable identities, exact peer-cell fixed
effects, and two-way swimmer/meet CR1 covariance, with Holm correction.
"""
from __future__ import annotations

from swimresearch.research_storage import ROOT, open_table, digest as table_digest, stored

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, t

from swimresearch.analysis.analyze_200_evenness_significance import holm_adjust
from swimresearch.analysis.analyze_200_split_ratios import validated_200_quarters

STROKES = ("free", "back", "breast", "fly")
PAIRS = tuple(itertools.combinations(STROKES, 2))


def load_selected(path: Path):
    hundreds, twohundreds = {}, {}
    audit = Counter()
    digest = hashlib.sha256()
    if stored(path):
        input_digest = table_digest(path)
    else:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        input_digest = digest.hexdigest()
    with open_table(path) as stream:
        for source in csv.DictReader(stream):
            audit["input_rows"] += 1
            if (source["course"] not in {"Y", "L"}
                    or source["stroke"] not in STROKES
                    or source["distance"] not in {"100", "200"}
                    or source["gender"] not in {"M", "F"}
                    or source["status"] != "valid" or not source["age"]):
                continue
            age, seconds = int(source["age"]), float(source["time_seconds"])
            if not 8 <= age <= 19 or not math.isfinite(seconds) or seconds <= 0:
                continue
            row = {"swimmer": source["swimmer_id"], "meet": source["meet_id"],
                   "year": int(source["meet_start_date"][:4]),
                   "age": age, "sex": source["gender"], "course": source["course"],
                   "stroke": source["stroke"], "time": seconds,
                   "stable": source["identity_quality"] != "meet_local"}
            key = (row["meet"], row["swimmer"], row["sex"], row["course"], row["stroke"])
            if source["distance"] == "100":
                if key not in hundreds or seconds < hundreds[key]["time"]:
                    hundreds[key] = row
            elif source["split_conflict"].lower() != "true":
                quarters = validated_200_quarters(source)
                if quarters is None:
                    continue
                # Require physical 50-unit checkpoints, rather than just equal spacing.
                splits = json.loads(source["split_times_seconds"])
                if [item["distance"] for item in splits] != [50, 100, 150, 200]:
                    continue
                audit["valid_200_four_splits"] += 1
                row["all_four"] = float(np.std(quarters) / np.mean(quarters))
                row["last_three"] = float(np.std(quarters[1:]) / np.mean(quarters[1:]))
                priority = (source["round"] != "prelim", seconds)
                if key not in twohundreds or priority < twohundreds[key][0]:
                    twohundreds[key] = (priority, row)
    audit["selected_100_swimmer_meet_strokes"] = len(hundreds)
    audit["selected_200_swimmer_meet_strokes"] = len(twohundreds)
    return list(hundreds.values()), [value[1] for value in twohundreds.values()], dict(audit), input_digest


def stroke_cells(rows, course, sex, a, b, stable, minimum):
    by_person = defaultdict(dict)
    for row in rows:
        if row["course"] == course and row["sex"] == sex and (row["stable"] or not stable):
            by_person[(row["meet"], row["swimmer"])][row["stroke"]] = row
    cells = defaultdict(list)
    for (meet, swimmer), strokes in by_person.items():
        if a in strokes and b in strokes and strokes[a]["age"] == strokes[b]["age"]:
            first, second = strokes[a], strokes[b]
            cells[(meet, first["age"])].append({**first, "x": first["time"], "y": second["time"]})
    return [cell for cell in cells.values() if len(cell) >= minimum]


def evenness_cells(rows, course, stroke, metric, stable, minimum):
    cells = defaultdict(list)
    for row in rows:
        if row["course"] == course and row["stroke"] == stroke and (row["stable"] or not stable):
            cells[(row["meet"], row["age"], row["sex"])].append({**row, "x": row["time"], "y": row[metric]})
    return [cell for cell in cells.values() if len(cell) >= minimum]


def cluster_meat(scores, labels, n, parameters):
    sums = defaultdict(float)
    for score, label in zip(scores, labels):
        sums[label] += score
    groups = len(sums)
    if groups < 2 or n <= parameters:
        return math.nan, groups
    correction = groups / (groups - 1) * (n - 1) / (n - parameters)
    return correction * math.fsum(value * value for value in sums.values()), groups


def association(cells, inference=True):
    if not cells:
        return {}
    xs, ys, people, meets, years = [], [], [], [], []
    for cell in cells:
        count = len(cell)
        xs.extend((rankdata([row["x"] for row in cell]) - (count + 1) / 2) / count)
        ys.extend((rankdata([row["y"] for row in cell]) - (count + 1) / 2) / count)
        people.extend(row["swimmer"] for row in cell)
        meets.extend(row["meet"] for row in cell)
        years.extend(row["year"] for row in cell)
    x, y = np.array(xs), np.array(ys)
    xx, yy, xy = float(x @ x), float(y @ y), float(x @ y)
    if xx <= 0 or yy <= 0:
        return {}
    r = xy / math.sqrt(xx * yy)
    result = {"observations": len(x), "distinct_identities": len(set(people)),
              "meets": len(set(meets)), "peer_cells": len(cells), "rank_r": r}
    if inference:
        # FWL: peer-cell intercepts are removed by centering, so the slope is xy/xx.
        # Score sandwich includes both cluster dimensions minus their intersection.
        score = x * (y - (xy / xx) * x)
        parameters = len(cells) + 1
        person_v, person_g = cluster_meat(score, people, len(x), parameters)
        meet_v, meet_g = cluster_meat(score, meets, len(x), parameters)
        both_v, _ = cluster_meat(score, list(zip(people, meets)), len(x), parameters)
        variance = (person_v + meet_v - both_v) / (xx * yy)
        if not math.isfinite(variance) or variance <= 0 or min(person_g, meet_g) < 3:
            raise ValueError("Insufficient clusters or nonpositive two-way variance")
        se = math.sqrt(variance)
        df = min(person_g, meet_g) - 1
        half = float(t.ppf(0.975, df)) * se
        result.update({"cluster_se": se, "df": df,
                       "ci_low": max(-1.0, r - half), "ci_high": min(1.0, r + half),
                       "p_two_sided": float(2 * t.sf(abs(r / se), df))})
    return result


def summarize(hundreds, twohundreds, minimum):
    rows = []
    for course in ("Y", "L"):
        for sex in ("F", "M"):
            for a, b in PAIRS:
                primary = stroke_cells(hundreds, course, sex, a, b, True, minimum)
                broad = stroke_cells(hundreds, course, sex, a, b, False, minimum)
                rows.append({"analysis": "100_stroke", "course": course, "sex": sex,
                             "stroke_a": a, "stroke_b": b, "metric": "paired_times",
                             **association(primary), "all_identities_rank_r": association(broad, False).get("rank_r", ""),
                             "all_identities_observations": association(broad, False).get("observations", 0)})
        for stroke in STROKES:
            for metric in ("all_four", "last_three"):
                primary = evenness_cells(twohundreds, course, stroke, metric, True, minimum)
                broad = evenness_cells(twohundreds, course, stroke, metric, False, minimum)
                rows.append({"analysis": "200_evenness", "course": course, "sex": "All",
                             "stroke_a": stroke, "stroke_b": "", "metric": metric,
                             **association(primary), "all_identities_rank_r": association(broad, False).get("rank_r", ""),
                             "all_identities_observations": association(broad, False).get("observations", 0)})
    rows = [row for row in rows if "p_two_sided" in row]
    for family in ("100_stroke", "200_evenness"):
        selected = [row for row in rows if row["analysis"] == family]
        for row, p in zip(selected, holm_adjust([row["p_two_sided"] for row in selected])):
            row["holm_p_family"] = p
    for row, p in zip(rows, holm_adjust([row["p_two_sided"] for row in rows])):
        row["holm_p_all_tests"] = p
    for row in rows:
        if row["analysis"] == "100_stroke":
            cells = stroke_cells(hundreds, row["course"], row["sex"], row["stroke_a"], row["stroke_b"], True, minimum)
            large = stroke_cells(hundreds, row["course"], row["sex"], row["stroke_a"], row["stroke_b"], True, 16)
        else:
            cells = evenness_cells(twohundreds, row["course"], row["stroke_a"], row["metric"], True, minimum)
            large = evenness_cells(twohundreds, row["course"], row["stroke_a"], row["metric"], True, 16)
        row["minimum_16_rank_r"] = association(large, False).get("rank_r", "")
        years = sorted({cell[0]["year"] for cell in cells})
        dropped = [association([cell for cell in cells if cell[0]["year"] != year], False)["rank_r"] for year in years]
        row["leave_year_out_r_min"], row["leave_year_out_r_max"] = min(dropped), max(dropped)
    return rows


def pformat(p):
    return f"{p:.2g}" if p < 0.0001 else f"{p:.4f}"


def report(rows, audit, path, minimum):
    lines = ["# Expanded Illinois stroke and split-evenness significance", "",
             f"Input: `{path}` ({audit['input_rows']:,} rows), ages 8–19, SCY and LCM separately. This rerun uses the rolling 2021-09-30 through 2026-09-30 collection; it differs from the older 2018–2026 championship/trove cohort.", "",
             "For stroke comparisons, select the fastest valid 100 per swimmer/meet/stroke and require the same exact age in the two strokes. For 200 evenness, select a split-valid prelim where available, otherwise the fastest split-valid race per swimmer/meet/stroke. Splits must have four validated physical 50 checkpoints and no recorded conflict. Unevenness is SD/mean; splits 2–4 remove the start-affected first 50.", "",
             f"Rank both measures within each meet/exact-age/sex cell with at least {minimum} stable swimmer identities, then correlate the centered percentile ranks. Primary inference excludes meet-local identities, which cannot be linked safely across meets. All-identity coefficients are descriptive sensitivity estimates. Sex is separate for stroke-pair comparisons and matched within cells for pooled evenness results.", "",
             "Test H0: the pooled conditional association is zero using regression with peer-cell fixed effects and two-way swimmer/meet clustered CR1 standard errors. Small-sample correction counts all cell intercepts; t degrees of freedom are the smaller cluster count minus one. Confidence intervals use the same robust slope SE, rescaled to correlation units with observed rank variances; these are approximate regression-based intervals conditional on the observed ranking/cells. Holm adjustment is provided separately for the 24 stroke tests and 16 evenness tests, and additionally for all 40 tests together. Significance below uses the more stringent combined correction and alpha=0.05.", "",
             "The two-way covariance combines swimmer and meet covariance and subtracts their intersection, as in the [statsmodels reference implementation](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_cluster_2groups.html).", ""]
    stroke_results = [row for row in rows if row["analysis"] == "100_stroke"]
    late_results = [row for row in rows if row["analysis"] == "200_evenness" and row["metric"] == "last_three"]
    positive_significant = sum(row['rank_r'] > 0 and row['holm_p_all_tests'] < .05 for row in rows)
    positive_late = sum(row['rank_r'] > 0 and row['holm_p_all_tests'] < .05 for row in late_results)
    positive_checks = sum(row['leave_year_out_r_min'] > 0 and row['minimum_16_rank_r'] != '' and row['minimum_16_rank_r'] > 0 for row in rows)
    lines.extend(["## Findings", "",
        f"{positive_significant}/{len(rows)} primary associations are positive and significant after the combined Holm correction. The 100-stroke rank correlations range from {min(row['rank_r'] for row in stroke_results):.3f} to {max(row['rank_r'] for row in stroke_results):.3f}; the largest adjusted stroke p-value is {pformat(max(row['holm_p_all_tests'] for row in stroke_results))}. Interpret these as shared relative performance in the observed cohort; no direct contrast identifies a uniquely strongest stroke pairing.", "",
        f"{positive_late}/{len(late_results)} evenness associations are positive and significant when the first 50 is excluded. These last-three correlations range from {min(row['rank_r'] for row in late_results):.3f} to {max(row['rank_r'] for row in late_results):.3f}; the largest adjusted p-value is {pformat(max(row['holm_p_all_tests'] for row in late_results))}. No direct between-stroke contrast is tested.", "",
        f"{positive_checks}/{len(rows)} associations remain positive when each available year is omitted in turn and when the minimum peer-cell size increases to 16. Including meet-local identities changes any evenness coefficient by at most {max(abs(row['rank_r'] - row['all_identities_rank_r']) for row in rows if row['analysis']=='200_evenness'):.3f}. These checks concern association; they do not test a causal pacing intervention.", ""])
    for family in ("100_stroke", "200_evenness"):
        selected = [row for row in rows if row["analysis"] == family]
        lines.extend([f"## {family.replace('_', ' ')}", "",
                      f"{sum(row['holm_p_all_tests'] < 0.05 for row in selected)}/{len(selected)} associations significant after correction across all {len(rows)} tests.", "",
                      "| Course | Sex | Stroke/pair | Metric | Observations | Stable swimmers | Meets | Within-cell r (95% robust CI) | Raw p | Holm p, all tests |",
                      "|---|---|---|---|---:|---:|---:|---:|---:|---:|"])
        for row in selected:
            pair = row['stroke_a'] + (f" / {row['stroke_b']}" if row['stroke_b'] else "")
            lines.append(f"| {'SCY' if row['course']=='Y' else 'LCM'} | {row['sex']} | {pair} | {row['metric']} | {row['observations']:,} | {row['distinct_identities']:,} | {row['meets']} | {row['rank_r']:+.3f} ({row['ci_low']:+.3f}, {row['ci_high']:+.3f}) | {pformat(row['p_two_sided'])} | {pformat(row['holm_p_all_tests'])} |")
        lines.append("")
    lines.extend(["## Interpretation and limits", "",
                  "Positive stroke correlations mean swimmers who are faster than same-age/same-sex peers in one stroke tend to be faster in the other stroke too. Positive evenness correlations mean slower races tend to have more uneven splits. Association does not establish a benefit from deliberately equalizing splits, a training effect, persistent stroke preference, or next-year predictive value.", "",
                  "The CSV includes all-identity point estimates, a minimum-cell-size-16 check, and leave-one-year-out coefficient ranges. Those ranges are robustness checks, not confidence intervals. The partial 2021 collection is not a full season. Meet participation and stroke choice remain selected; meet-local results are excluded from primary inference. Identity errors and dependence beyond swimmer/meet clusters remain possible. Changes from the old analysis combine a changed cohort and stricter matching, so they are not a formal test of historical change. Differences between stroke coefficients or between yards/meters require a direct contrast test and cannot be inferred from separate significance tests.", "",
                  "Reproduce: `python -m swimresearch.analysis.analyze_expanded_significance`."])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/illinois_five_year/times.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "output/illinois_expanded_analysis")
    parser.add_argument("--minimum-cell", type=int, default=8)
    args = parser.parse_args()
    hundreds, twohundreds, audit, digest = load_selected(args.input)
    print(json.dumps(audit), flush=True)
    rows = summarize(hundreds, twohundreds, args.minimum_cell)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "significance.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "report.md").write_text(report(rows, audit, args.input, args.minimum_cell))
    (args.output / "manifest.json").write_text(json.dumps({"input": str(args.input.resolve()), "sha256": digest,
        "minimum_cell": args.minimum_cell, "audit": audit, "tests": len(rows),
        "significant_combined_holm": sum(row["holm_p_all_tests"] < 0.05 for row in rows)}, indent=2) + "\n")
    print(f"Wrote {len(rows)} tests to {args.output}")


if __name__ == "__main__":
    main()
