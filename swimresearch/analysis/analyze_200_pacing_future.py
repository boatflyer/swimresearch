"""Test whether 200-yard freestyle pacing predicts next-year peer-relative time.

Only aggregate outputs are written. Swimmer identities remain in memory.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t

from swimresearch.analysis.analyze_200_split_ratios import validated_200_quarters
from swimresearch.analysis.analyze_illinois_pacing import OUT, RACES, read_races


MIN_PEERS = 16
PRIMARY = "cv_last_three"
SENSITIVITY = "cv_all_four"
REPORT_PATH = OUT / "pacing_future_improvement.md"
SUMMARY_PATH = OUT / "pacing_future_improvement.csv"
FIGURE_PATH = OUT / "pacing_future_improvement.png"


def coefficient_of_variation(values: tuple[float, ...]) -> float:
    return 100 * statistics.pstdev(values) / statistics.mean(values)


def load_records() -> tuple[list[dict], dict]:
    """Deduplicate exact race tuples and keep times even when splits are absent."""
    rows = read_races(RACES)
    eligible = []
    seen = set()
    duplicate_rows = 0
    for row in rows:
        try:
            year = int(row["series"][:4])
            age = int(row["age"])
            seconds = float(row["time_seconds"])
        except (TypeError, ValueError):
            continue
        if (row["distance"] != "200" or row["course"] != "Y" or row["stroke"] != "free"
                or row["gender"] not in {"F", "M"} or not 8 <= age <= 19
                or not math.isfinite(seconds) or seconds <= 0 or not row["swimmer_id"]):
            continue
        # Across-source duplicates have the same swimmer, date, event and time.
        dedup_key = (row["swimmer_id"], row["date"], row["course"], row["distance"], row["stroke"], seconds)
        if dedup_key in seen:
            duplicate_rows += 1
            continue
        seen.add(dedup_key)
        item = {
            "swimmer_id": row["swimmer_id"], "year": year, "age": age,
            "sex": row["gender"], "time": seconds, "date": row["date"],
            "meet_class": row["meet_type"],
        }
        quarters = validated_200_quarters(row)
        if quarters is not None:
            item["cv_all_four"] = coefficient_of_variation(quarters)
            item["cv_last_three"] = coefficient_of_variation(quarters[1:])
        eligible.append(item)
    metrics = {
        "input_rows": len(rows), "eligible_unique_time_rows": len(eligible),
        "duplicate_rows_removed": duplicate_rows,
        "split_valid_rows": sum("cv_last_three" in row for row in eligible),
    }
    return eligible, metrics


def annual_records(records: list[dict]) -> tuple[dict[tuple, dict], dict[tuple, dict]]:
    """Use annual best times; pacing is median CV across valid races in that year."""
    best = {}
    pacing_values: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in records:
        identity = (row["swimmer_id"], row["year"], row["sex"])
        if identity not in best or row["time"] < best[identity]["time"]:
            best[identity] = row
        if "cv_last_three" in row:
            pace_key = (row["swimmer_id"], row["year"], row["sex"], row["age"])
            pacing_values[pace_key]["cv_last_three"].append(row["cv_last_three"])
            pacing_values[pace_key]["cv_all_four"].append(row["cv_all_four"])
    pacing = {
        key: {measure: float(np.median(values)) for measure, values in measures.items()}
        for key, measures in pacing_values.items()
    }
    return best, pacing


def peer_scores(best: dict[tuple, dict]) -> tuple[dict[tuple, dict], dict]:
    """Center annual bests on the same-year, age, and sex peer median."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in best.values():
        groups[(row["year"], row["age"], row["sex"])].append(row)
    scores = {}
    cell_sizes = []
    for key, group in groups.items():
        if len(group) < MIN_PEERS:
            continue
        median_time = float(np.median([row["time"] for row in group]))
        cell_sizes.append(len(group))
        for row in group:
            identity = (row["swimmer_id"], row["year"], row["sex"])
            scores[identity] = {
                "relative_time_percent": 100 * (row["time"] / median_time - 1),
                "age": row["age"], "time": row["time"],
                "peer_median": median_time,
            }
    return scores, {"eligible_peer_cells": len(cell_sizes),
                    "median_peer_cell_size": float(np.median(cell_sizes)) if cell_sizes else 0,
                    "excluded_small_peer_cells": sum(len(group) < MIN_PEERS for group in groups.values())}


def transition_rows(best: dict[tuple, dict], pacing: dict[tuple, dict], scores: dict[tuple, dict]) -> list[dict]:
    transitions = []
    for identity, current in best.items():
        swimmer_id, year, sex = identity
        if current["age"] >= 19:
            continue
        future_key = (swimmer_id, year + 1, sex)
        base_score, next_score = scores.get(identity), scores.get(future_key)
        pace = pacing.get((swimmer_id, year, sex, current["age"]))
        if base_score is None or next_score is None or pace is None:
            continue
        transitions.append({
            "swimmer_id": swimmer_id, "year": year, "age": current["age"], "sex": sex,
            "current_relative_time": base_score["relative_time_percent"],
            "next_relative_time": next_score["relative_time_percent"],
            "cv_last_three": pace["cv_last_three"], "cv_all_four": pace["cv_all_four"],
        })
    return transitions


def design_matrix(rows: list[dict], measure: str, include_pacing: bool = True) -> tuple[np.ndarray, list[str]]:
    """OLS controls: current standing, baseline age, sex, and baseline year."""
    columns = [np.ones(len(rows))]
    names = ["intercept"]
    if include_pacing:
        columns.append(np.array([r[measure] for r in rows], dtype=float))
        names.append(measure)
    columns.append(np.array([r["current_relative_time"] for r in rows], dtype=float))
    names.append("current_relative_time")
    for field in ("age", "sex", "year"):
        levels = sorted({r[field] for r in rows})
        for level in levels[1:]:
            columns.append(np.array([float(r[field] == level) for r in rows]))
            names.append(f"{field}_{level}")
    return np.column_stack(columns), names


def fit_clustered_ols(rows: list[dict], measure: str, include_pacing: bool = True) -> dict:
    """OLS with a small-sample cluster-robust covariance by swimmer."""
    x, names = design_matrix(rows, measure, include_pacing)
    y = np.array([r["next_relative_time"] for r in rows], dtype=float)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ beta
    bread = np.linalg.pinv(x.T @ x)
    clusters: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        clusters[row["swimmer_id"]].append(index)
    meat = np.zeros((x.shape[1], x.shape[1]))
    for indexes in clusters.values():
        score = x[indexes].T @ residual[indexes]
        meat += np.outer(score, score)
    n, k, g = len(rows), x.shape[1], len(clusters)
    correction = (g / (g - 1)) * ((n - 1) / (n - k)) if g > 1 and n > k else 1.0
    covariance = correction * bread @ meat @ bread
    errors = np.sqrt(np.maximum(np.diag(covariance), 0))
    r_squared = 1 - float(residual @ residual) / float(((y - y.mean()) ** 2).sum())
    result = {"names": names, "beta": beta, "se": errors, "r_squared": r_squared,
              "n_rows": n, "n_swimmers": g, "design_columns": k}
    if include_pacing:
        index = names.index(measure)
        statistic = beta[index] / errors[index] if errors[index] else 0.0
        result.update({"coefficient": float(beta[index]), "se_coefficient": float(errors[index]),
                       "statistic": float(statistic),
                       "p_value": float(2 * student_t.sf(abs(statistic), max(1, g - 1)))})
    return result


def fit_within_swimmer(rows: list[dict], measure: str) -> tuple[list[dict], dict]:
    """Demean repeated transitions by swimmer, then fit age/year adjusted OLS."""
    counts = defaultdict(int)
    for row in rows:
        counts[row["swimmer_id"]] += 1
    repeated = [row for row in rows if counts[row["swimmer_id"]] >= 2]
    x, names = design_matrix(repeated, measure, include_pacing=True)
    y = np.array([r["next_relative_time"] for r in repeated], dtype=float)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(repeated):
        groups[row["swimmer_id"]].append(index)
    for indexes in groups.values():
        x[indexes] -= x[indexes].mean(axis=0)
        y[indexes] -= y[indexes].mean()
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ beta
    bread = np.linalg.pinv(x.T @ x)
    meat = np.zeros((x.shape[1], x.shape[1]))
    for indexes in groups.values():
        score = x[indexes].T @ residual[indexes]
        meat += np.outer(score, score)
    n, rank, g = len(repeated), np.linalg.matrix_rank(x), len(groups)
    correction = (g / (g - 1)) * ((n - 1) / (n - rank)) if g > 1 and n > rank else 1.0
    covariance = correction * bread @ meat @ bread
    errors = np.sqrt(np.maximum(np.diag(covariance), 0))
    index = names.index(measure)
    statistic = beta[index] / errors[index] if errors[index] else 0.0
    y_total = float((y - y.mean()) @ (y - y.mean()))
    r_squared = 1 - float(residual @ residual) / y_total if y_total > 0 else 0.0
    result = {"coefficient": float(beta[index]), "se_coefficient": float(errors[index]),
              "p_value": float(2 * student_t.sf(abs(statistic), max(1, g - 1))),
              "n_rows": n, "n_swimmers": g, "r_squared": r_squared,
              "names": names, "beta": beta, "se": errors}
    return repeated, result


def summarize_model(rows: list[dict], measure: str) -> dict:
    full = fit_clustered_ols(rows, measure, include_pacing=True)
    baseline = fit_clustered_ols(rows, measure, include_pacing=False)
    cv_values = np.array([row[measure] for row in rows])
    q25, q75 = np.quantile(cv_values, [.25, .75])
    spread = float(q75 - q25)
    estimate = full["coefficient"] * spread
    critical = float(student_t.ppf(.975, max(1, full["n_swimmers"] - 1)))
    half_width = critical * full["se_coefficient"] * spread
    return {
        "measure": measure, "transitions": full["n_rows"], "swimmers": full["n_swimmers"],
        "cv_q25": float(q25), "cv_q75": float(q75), "cv_iqr": spread,
        "coefficient_per_cv_point": full["coefficient"],
        "coefficient_se": full["se_coefficient"], "p_value": full["p_value"],
        "iqr_effect_pp": estimate, "iqr_ci_low": estimate - half_width,
        "iqr_ci_high": estimate + half_width,
        "baseline_r_squared": baseline["r_squared"], "full_r_squared": full["r_squared"],
        "delta_r_squared": full["r_squared"] - baseline["r_squared"],
    }


def summarize_within_swimmer(rows: list[dict], measure: str) -> dict:
    repeated, full = fit_within_swimmer(rows, measure)
    baseline_rows = repeated
    # Remove the pacing column while retaining the same within-swimmer sample.
    x_base, _ = design_matrix(baseline_rows, measure, include_pacing=False)
    y_base = np.array([r["next_relative_time"] for r in baseline_rows], dtype=float)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(baseline_rows):
        groups[row["swimmer_id"]].append(index)
    for indexes in groups.values():
        x_base[indexes] -= x_base[indexes].mean(axis=0)
        y_base[indexes] -= y_base[indexes].mean()
    base_beta = np.linalg.lstsq(x_base, y_base, rcond=None)[0]
    base_residual = y_base - x_base @ base_beta
    base_total = float((y_base - y_base.mean()) @ (y_base - y_base.mean()))
    base_r2 = 1 - float(base_residual @ base_residual) / base_total if base_total > 0 else 0.0
    centered_cv = []
    by_swimmer = defaultdict(list)
    for row in repeated:
        by_swimmer[row["swimmer_id"]].append(row[measure])
    for row in repeated:
        centered_cv.append(row[measure] - float(np.mean(by_swimmer[row["swimmer_id"]])))
    q25, q75 = np.quantile(centered_cv, [.25, .75])
    spread = float(q75 - q25)
    estimate = full["coefficient"] * spread
    critical = float(student_t.ppf(.975, max(1, full["n_swimmers"] - 1)))
    half_width = critical * full["se_coefficient"] * spread
    return {
        "measure": measure + "_within", "transitions": full["n_rows"], "swimmers": full["n_swimmers"],
        "cv_q25": float(q25), "cv_q75": float(q75), "cv_iqr": spread,
        "coefficient_per_cv_point": full["coefficient"], "coefficient_se": full["se_coefficient"],
        "p_value": full["p_value"], "iqr_effect_pp": estimate,
        "iqr_ci_low": estimate - half_width, "iqr_ci_high": estimate + half_width,
        "baseline_r_squared": base_r2, "full_r_squared": full["r_squared"],
        "delta_r_squared": full["r_squared"] - base_r2,
    }


def chart(results: list[dict]) -> None:
    labels = ["Splits 2–4 CV, pooled", "All four 50s CV, pooled", "Splits 2–4 CV, within swimmer"]
    y = np.arange(len(results))
    estimates = np.array([row["iqr_effect_pp"] for row in results])
    lower = estimates - np.array([row["iqr_ci_low"] for row in results])
    upper = np.array([row["iqr_ci_high"] for row in results]) - estimates
    fig, ax = plt.subplots(figsize=(8.2, 3.2))
    ax.errorbar(estimates, y, xerr=np.vstack([lower, upper]), fmt="o", capsize=4,
                color="#17689b", linewidth=1.7)
    ax.axvline(0, color="#777777", linewidth=1, linestyle="--")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Next-year time relative to age peers (%)\n75th vs 25th percentile of prior-year split CV")
    ax.set_title("Does 200-yard freestyle pacing predict next-year performance?")
    ax.grid(axis="x", alpha=.2)
    for ypos, row in zip(y, results):
        ax.annotate(f"{row['iqr_effect_pp']:+.2f}%", (row["iqr_effect_pp"], ypos),
                    xytext=(6, 0), textcoords="offset points", fontsize=9, va="center")
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_summary(results: list[dict]) -> None:
    fields = ["measure", "transitions", "swimmers", "cv_q25", "cv_q75",
              "coefficient_per_cv_point", "coefficient_se", "p_value",
              "iqr_effect_pp", "iqr_ci_low", "iqr_ci_high", "baseline_r_squared",
              "full_r_squared", "delta_r_squared"]
    with SUMMARY_PATH.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({key: row[key] for key in fields})


def report(results: list[dict], metrics: dict, peer_metrics: dict, transitions: list[dict]) -> str:
    primary = results[0]
    lines = [
        "# Does 200-yard freestyle pacing predict next-year performance?", "",
        "## Question and method", "",
        "Among Illinois swimmers with a valid 200-yard freestyle split in one year and a timed 200 freestyle the next calendar year, does more uneven pacing predict a slower next-year result relative to same-age, same-sex peers? This is a prospective association; it does not test whether changing pacing causes improvement or directly measure endurance.", "",
        "We deduplicated matching swimmer/date/event/time rows. For each swimmer-year, the pacing measure is the median coefficient of variation (CV) across all available split-valid races. CV is calculated across splits 2–4 for the primary measure, reducing the dive's influence; all four 50s are a sensitivity check. Annual best times use all eligible 200 freestyle results, including rows without splits. Each annual best is expressed as a percent difference from the median time of the same-year, same-age, same-sex peer group (minimum 16 swimmers). The pooled model predicts next year's peer-relative time, adjusting for current peer-relative time, baseline age, sex, and year. Repeated transitions by one swimmer are handled with swimmer-clustered standard errors. A third model compares each swimmer's more and less even years against their own average and keeps only swimmers with at least two transitions.", "",
        f"The sample contains {metrics['eligible_unique_time_rows']:,} distinct eligible timed rows, of which {metrics['split_valid_rows']:,} have complete validated splits. After the peer-cell and consecutive-year requirements, the model uses {len(transitions):,} swimmer-year transitions from {len({r['swimmer_id'] for r in transitions}):,} swimmers. The median qualifying peer-cell size is {peer_metrics['median_peer_cell_size']:.0f}.", "",
        "A positive estimate means higher prior-year unevenness is associated with a slower next-year result relative to age peers, after the listed adjustments. The pooled-model contrast compares the 75th and 25th percentiles of observed split CV; the within-swimmer row compares the 75th and 25th percentiles of deviations from each swimmer's own average.", "",
        "## Results", "",
        "| Prior-year pacing measure | Transitions | Swimmers | CV contrast, 25th–75th percentile | Adjusted next-year difference | 95% CI | p | Added R² |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row, label in zip(results, ("Splits 2–4 CV, pooled", "All four 50s CV, pooled", "Splits 2–4 CV, within swimmer")):
        direction = "slower" if row["iqr_effect_pp"] > 0 else "faster"
        contrast_label = f"{row['cv_q25']:.2f}–{row['cv_q75']:.2f}"
        if label.endswith("within swimmer"):
            contrast_label += " from own mean"
        lines.append(f"| {label} | {row['transitions']:,} | {row['swimmers']:,} | {contrast_label} | {row['iqr_effect_pp']:+.2f}% {direction} | {row['iqr_ci_low']:+.2f}% to {row['iqr_ci_high']:+.2f}% | {row['p_value']:.4g} | {row['delta_r_squared']:.4f} |")
    lines.extend([
        "", "![Adjusted next-year association by pacing measure](pacing_future_improvement.png)", "",
        f"For the primary measure, the estimated 75th-versus-25th CV contrast is {primary['iqr_effect_pp']:+.2f}% in next-year peer-relative time (95% CI {primary['iqr_ci_low']:+.2f}% to {primary['iqr_ci_high']:+.2f}%). The pacing measure adds {primary['delta_r_squared']:.4f} to R² beyond current peer standing and age/sex/year controls. This describes prediction in the observed records, not a coaching effect.", "",
        "## Limits", "",
        "This is a championship-record cohort with incomplete and uneven split coverage. The peer standard measures relative standing among observed meet participants, not all registered swimmers. Annual bests can reflect different numbers of race opportunities. Age and calendar-year controls cannot account for growth, training, injury, coaching, or technique. The 200-yard sample has more longitudinal coverage than long-course meters; conclusions apply to this event and cohort first.", "",
        f"Audit: {metrics['duplicate_rows_removed']:,} matching rows removed; {peer_metrics['excluded_small_peer_cells']} age/sex/year peer cells below {MIN_PEERS} swimmers were excluded. The [aggregate model table](pacing_future_improvement.csv) contains no swimmer-level identifiers.", "",
    ])
    return "\n".join(lines)


def main() -> None:
    records, metrics = load_records()
    best, pacing = annual_records(records)
    scores, peer_metrics = peer_scores(best)
    transitions = transition_rows(best, pacing, scores)
    results = [summarize_model(transitions, PRIMARY), summarize_model(transitions, SENSITIVITY),
               summarize_within_swimmer(transitions, PRIMARY)]
    OUT.mkdir(parents=True, exist_ok=True)
    chart(results)
    write_summary(results)
    REPORT_PATH.write_text(report(results, metrics, peer_metrics, transitions))
    print(f"Analyzed {len(transitions):,} consecutive-year transitions across {len({r['swimmer_id'] for r in transitions}):,} swimmers")


if __name__ == "__main__":
    main()
