"""Reproduce the World Aquatics study, sensitivity checks, and exportable figures."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

from swimresearch.analysis.analyze_ranked_strokes import ROOT, STROKES as RANKED_STROKE_CODES, analyze, read_csv, write_csv

DATA = ROOT / "data/world_aquatics"
OUT = ROOT / "output/world_aquatics"
STROKES = tuple(RANKED_STROKE_CODES.values())
PAIRS = list(combinations(STROKES, 2))
LABELS = {"free": "Free", "back": "Back", "breast": "Breast", "fly": "Fly"}


def row_correlations(x, y):
    x = x - x.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)
    denominator = np.sqrt(np.sum(x * x, axis=-1) * np.sum(y * y, axis=-1))
    return np.divide(np.sum(x * y, axis=-1), denominator, out=np.full_like(denominator, np.nan), where=denominator > 0)


def estimates(x, y, rng, replicates=2000):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    empty = dict.fromkeys(("pearson_r", "spearman_rho", "pearson_low", "pearson_high", "spearman_low", "spearman_high"))
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return empty
    result = {"pearson_r": float(row_correlations(x, y)), "spearman_rho": float(row_correlations(rankdata(x), rankdata(y))), "pearson_low": None, "pearson_high": None, "spearman_low": None, "spearman_high": None}
    if len(x) >= 8 and replicates:
        indices = rng.integers(0, len(x), size=(replicates, len(x)))
        bx, by = x[indices], y[indices]
        pearson = row_correlations(bx, by)
        spearman = row_correlations(rankdata(bx, axis=1), rankdata(by, axis=1))
        for label, values in (("pearson", pearson), ("spearman", spearman)):
            finite = values[np.isfinite(values)]
            if len(finite) >= replicates * 0.95:
                low, high = np.quantile(finite, [0.025, 0.975])
                result[f"{label}_low"], result[f"{label}_high"] = float(low), float(high)
    return result


def close_mature_times(a, b):
    try:
        return float(a["age_at_swim"]) >= 16 and float(b["age_at_swim"]) >= 16 and abs((date.fromisoformat(a["date"]) - date.fromisoformat(b["date"])).days) <= 3 * 365.25
    except (ValueError, TypeError):
        return False


def enhanced_correlations(wide, evidence, replicates, eligible):
    metadata = {(r["swimmer_id"], r["stroke"]): r for r in evidence}
    rng = np.random.default_rng(20260920)
    output = []
    scopes = sorted({(r["gender"], r["anchor_stroke"], int(r["top_n"])) for r in wide})
    for gender, anchor, top in scopes:
        if (gender, anchor, top) not in eligible:
            continue
        cohort = [r for r in wide if (r["gender"], r["anchor_stroke"], int(r["top_n"])) == (gender, anchor, top)]
        complete = [r for r in cohort if all(r[s] != "" for s in STROKES)]
        for policy, records in (("pairwise", cohort), ("complete", complete), ("age16_and_within3years", cohort)):
            for a, b in PAIRS:
                matched = [r for r in records if r[a] != "" and r[b] != ""]
                if policy == "age16_and_within3years":
                    matched = [r for r in matched if close_mature_times(metadata[(r["swimmer_id"], a)], metadata[(r["swimmer_id"], b)])]
                output.append({"gender": gender, "anchor_stroke": anchor, "top_n": top, "missing_policy": policy, "stroke_a": a, "stroke_b": b, "cohort_n": len(cohort), "paired_n": len(matched), **estimates([float(r[a]) for r in matched], [float(r[b]) for r in matched], rng, replicates if policy in {"pairwise", "complete"} else 0)})
    return output


def all_swimmer_correlations(times, evidence, athletes, statuses, replicates):
    """Correlate each pair over the full collected athlete universe."""
    details = {(r["swimmer_id"], r["stroke"]): r for r in evidence}
    names = {r["swimmer_id"]: r["name"] for r in athletes}
    best = {}
    for row in times:
        key = (row["gender"], row["swimmer_id"], row["stroke"])
        if key not in best or float(row["time_seconds"]) < float(best[key]["time_seconds"]):
            best[key] = row
    records = []
    for gender in ("M", "F"):
        swimmer_ids = sorted({r["swimmer_id"] for r in athletes if r["gender"] == gender})
        for swimmer_id in swimmer_ids:
            records.append({
                "gender": gender,
                "swimmer_id": swimmer_id,
                "name": names[swimmer_id],
                "profile_status": statuses[swimmer_id],
                **{stroke: best.get((gender, swimmer_id, stroke), {}).get("time_seconds", "") for stroke in STROKES},
            })

    rng = np.random.default_rng(20260920)
    output = []
    for gender in ("M", "F"):
        universe = [r for r in records if r["gender"] == gender]
        complete = [r for r in universe if all(r[s] != "" for s in STROKES)]
        for policy, candidates in (("pairwise", universe), ("complete", complete), ("age16_and_within3years", universe)):
            for a, b in PAIRS:
                matched = [r for r in candidates if r[a] != "" and r[b] != ""]
                if policy == "age16_and_within3years":
                    matched = [
                        r for r in matched
                        if (r["swimmer_id"], a) in details
                        and (r["swimmer_id"], b) in details
                        and close_mature_times(details[(r["swimmer_id"], a)], details[(r["swimmer_id"], b)])
                    ]
                output.append({
                    "gender": gender,
                    "population": "all_collected_swimmers",
                    "missing_policy": policy,
                    "stroke_a": a,
                    "stroke_b": b,
                    "universe_n": len(universe),
                    "paired_n": len(matched),
                    "missing_n": len(universe) - len(matched),
                    **estimates(
                        [float(r[a]) for r in matched],
                        [float(r[b]) for r in matched],
                        rng,
                        replicates if policy in {"pairwise", "complete"} else 0,
                    ),
                })
    return records, output


def plot_all_swimmers(rows):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), layout="constrained")
    for ax, gender in zip(axes, ("M", "F")):
        selected = [r for r in rows if r["gender"] == gender and r["missing_policy"] == "pairwise"]
        for index, row in enumerate(selected):
            value = row["spearman_rho"]
            if value is None:
                continue
            color = "#16658c" if row["paired_n"] >= 20 else "#b96918"
            if row["spearman_low"] is not None:
                ax.hlines(index, row["spearman_low"], row["spearman_high"], color=color, linewidth=2)
            ax.plot(value, index, "o", color=color, markersize=7)
            ax.text(1.03, index, f"{value:+.2f}  n={row['paired_n']}", va="center", fontsize=9)
        ax.set_yticks(range(len(selected)), [f"{LABELS[r['stroke_a']]} / {LABELS[r['stroke_b']]}" for r in selected])
        ax.invert_yaxis()
        ax.set_xlim(-1.02, 1.43)
        ax.set_xticks(np.linspace(-1, 1, 5))
        ax.axvline(0, color="#aaa", linewidth=1, linestyle="--")
        ax.set_title(f"{'Men' if gender == 'M' else 'Women'} · {selected[0]['universe_n']:,} collected swimmers", loc="left", fontweight="bold")
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.supxlabel("Spearman correlation · bars show paired bootstrap 95% intervals")
    fig.suptitle("Pairwise correlations across all collected swimmers\n100 m LCM lifetime bests · each pair uses everyone with both times", fontsize=15, fontweight="bold")
    fig.savefig(OUT / "all_swimmers.png", dpi=180, bbox_inches="tight")
    fig.savefig(OUT / "all_swimmers.svg", bbox_inches="tight")
    plt.close(fig)


def plot_correlations(rows):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    for i, top in enumerate((100, 200)):
        for j, gender in enumerate(("M", "F")):
            ax = axes[i, j]
            chosen = {(r["anchor_stroke"], r["stroke_a"], r["stroke_b"]): r for r in rows if r["gender"] == gender and r["top_n"] == top and r["missing_policy"] == "pairwise"}
            values = np.array([
                [chosen.get((anchor, a, b), {}).get("spearman_rho") if chosen.get((anchor, a, b), {}).get("spearman_rho") is not None else np.nan for a, b in PAIRS]
                for anchor in STROKES
            ], dtype=float)
            img = ax.imshow(values, vmin=-1, vmax=1, cmap="RdBu", aspect="auto")
            ax.set_xticks(range(6), [f"{LABELS[a]}–{LABELS[b]}" for a, b in PAIRS], rotation=30, ha="right")
            ax.set_yticks(range(4), [f"Top {LABELS[s]}" for s in STROKES])
            ax.set_title(f"{'Men' if gender == 'M' else 'Women'} · top {top} in each anchor stroke", loc="left", fontsize=12, fontweight="bold")
            for k, anchor in enumerate(STROKES):
                for l, (a, b) in enumerate(PAIRS):
                    row = chosen.get((anchor, a, b))
                    if row is None:
                        ax.text(l, k, "Pending", ha="center", va="center", fontsize=9, color="gray")
                        continue
                    value = row["spearman_rho"]
                    label = "—" if value is None else f"{value:+.2f}"
                    ax.text(l, k, f"{label}\nn={row['paired_n']}", ha="center", va="center", fontsize=9, color="white" if value is not None and abs(value) > 0.58 else "black")
    fig.colorbar(img, ax=axes, shrink=0.8, label="Spearman correlation of best times (seconds)")
    fig.suptitle("How stroke correlations change with the selected swimmers\n100 m LCM · lifetime bests · World Aquatics · pairwise available times", fontsize=16, fontweight="bold")
    fig.savefig(OUT / "correlations.png", dpi=180)
    fig.savefig(OUT / "correlations.svg")
    plt.close(fig)


def plot_coverage(coverage):
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), layout="constrained")
    fields = [f"{s}_n" for s in STROKES] + ["complete_n"]
    for ax, gender in zip(axes, ("M", "F")):
        chosen = [next(r for r in coverage if r["gender"] == gender and int(r["top_n"]) == top and r["anchor_stroke"] == anchor) for top in (100, 200) for anchor in STROKES]
        values = np.array([[100 * int(r[f]) / int(r["cohort_n"]) for f in fields] for r in chosen])
        ax.imshow(values, vmin=0, vmax=100, cmap="Blues", aspect="auto")
        ax.set_xticks(range(5), list(LABELS.values()) + ["All four"])
        ax.set_yticks(range(8), [f"Top {r['top_n']} {LABELS[r['anchor_stroke']]} ({r['profiles_checked']}/{r['cohort_n']} checked)" for r in chosen])
        ax.set_title("Men" if gender == "M" else "Women", loc="left", fontweight="bold")
        for i, row in enumerate(chosen):
            for j, field in enumerate(fields):
                ax.text(j, i, f"{int(row[field])}\n{values[i, j]:.0f}%", ha="center", va="center", fontsize=9, color="white" if values[i, j] > 60 else "black")
    fig.suptitle("Available times and complete four-stroke coverage\nKnown times; incomplete collection is labeled by profiles checked", fontsize=15, fontweight="bold")
    fig.savefig(OUT / "coverage.png", dpi=180)
    fig.savefig(OUT / "coverage.svg")
    plt.close(fig)


def plot_first_cohort(rows):
    selected = [r for r in rows if r["gender"] == "M" and r["anchor_stroke"] == "free" and r["top_n"] == 100 and r["missing_policy"] == "pairwise"]
    if not selected:
        return
    complete_n = next(r["paired_n"] for r in rows if r["gender"] == "M" and r["anchor_stroke"] == "free" and r["top_n"] == 100 and r["missing_policy"] == "complete")
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    for index, row in enumerate(selected):
        value = row["spearman_rho"]
        if value is None:
            continue
        color = "#b96918" if row["paired_n"] < 20 else "#16658c"
        if row["spearman_low"] is not None:
            ax.hlines(index, row["spearman_low"], row["spearman_high"], color=color, linewidth=2)
        ax.plot(value, index, "o", color=color, markersize=7)
        ax.text(1.04, index, f"{value:+.2f}   n={row['paired_n']}", va="center", fontsize=10)
    ax.set_yticks(range(len(selected)), [f"{LABELS[r['stroke_a']]} / {LABELS[r['stroke_b']]}" for r in selected])
    ax.invert_yaxis()
    ax.set_xlim(-1.02, 1.4)
    ax.set_xticks(np.linspace(-1, 1, 5))
    ax.axvline(0, color="#aaa", linewidth=1, linestyle="--")
    ax.set_xlabel("Spearman correlation · bars show paired bootstrap 95% intervals")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title("Preliminary: men's top 100 freestyle swimmers\n100 m LCM lifetime bests across all four strokes", loc="left", fontsize=15, fontweight="bold")
    fig.text(0.01, -0.03, f"Blue: at least 20 pairs. Orange: fewer than 20 pairs. Different rows use different subsets; {complete_n} swimmers have all four times.", fontsize=9)
    fig.savefig(OUT / "men_top100_free.png", dpi=180, bbox_inches="tight")
    fig.savefig(OUT / "men_top100_free.svg", bbox_inches="tight")
    plt.close(fig)


def fmt(value):
    return "—" if value is None else f"{value:.2f}"


def report(rows, all_rows, coverage, evidence, wide, collection, replicates):
    lines = ["# World Aquatics four-stroke study", "", "**Scope:** 100 m long course, men and women separately, all ages, lifetime bests. The main analysis uses every unique swimmer found in any of the four top-200 stroke lists; a swimmer does not have to rank in either stroke being compared.", "", f"Collected {collection['swimmers']:,} distinct swimmers and {collection['times']:,} relevant best times from World Aquatics. All eight ranking cutoffs were checked beyond rank 200. Where profile PBs are available, their ranked events were checked against the ranking response. Ranked times remain available even for profiles without a PB table.", "", f"Data snapshot: {collection['completed_at']}. Profiles not yet retrieved: **{collection['profiles_not_retrieved']}**. Retrieved profiles lacking PB tables: **{collection['profiles_unavailable']}**. Profiles whose PB table conflicted with the ranking identity: **{collection.get('profile_conflicts', 0)}** (only their ranking marks were retained).", "", "**Collection status:** " + ("All selected profiles were checked." if collection["complete"] else "INCOMPLETE: profile collection is still in progress. The all-swimmer estimates below use every currently known pair, but missing secondary PBs are substantial and differ by gender. Treat them as preliminary. Anchor-selected coefficients are restricted to fully checked cohorts."), "", "## Pairwise analysis across all collected swimmers", "", "Each row uses every collected swimmer of that gender with both relevant PBs. Selection into the overall dataset requires a top-200 time in at least one of the four strokes, but there is no top-N filter on the two strokes in a row.", "", "| Gender | Pair | Swimmers with both times | Pearson r | Spearman rho | Spearman bootstrap interval |", "|---|---|---:|---:|---:|---|"]
    for r in all_rows:
        if r["missing_policy"] == "pairwise":
            lines.append(f"| {r['gender']} | {r['stroke_a']} / {r['stroke_b']} | {r['paired_n']} | {fmt(r['pearson_r'])} | {fmt(r['spearman_rho'])} | {fmt(r['spearman_low'])} to {fmt(r['spearman_high'])} |")
    lines.extend(["", "![All-swimmer pairwise correlations](all_swimmers.png)", "", "## Anchor-selected coverage (comparison analysis)", "", "The tables below preserve the earlier top-100/top-200 anchor-stroke analysis for comparison.", "", "| Gender | Selected by | Top N | Actual cohort | Free | Back | Breast | Fly | All four | Profiles checked |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for r in coverage:
        lines.append(f"| {r['gender']} | {r['anchor_stroke']} | {r['top_n']} | {r['cohort_n']} | {r['free_n']} | {r['back_n']} | {r['breast_n']} | {r['fly_n']} | {r['complete_n']} | {r['profiles_checked']} |")
    first = [r for r in rows if r["gender"] == "M" and r["anchor_stroke"] == "free" and r["top_n"] == 100 and r["missing_policy"] == "pairwise"]
    if first:
        lines.extend(["", "## Anchor-selected example: men's top 100 freestyle", "", "The following estimates preserve the earlier analysis among the same selected top-100 freestylers. They are secondary to the all-swimmer pairwise analysis above.", "", "| Pair | Swimmers | Pearson r | Spearman rho | Spearman bootstrap interval |", "|---|---:|---:|---:|---|"])
        for r in first:
            lines.append(f"| {r['stroke_a']} / {r['stroke_b']} | {r['paired_n']} | {fmt(r['pearson_r'])} | {fmt(r['spearman_rho'])} | {fmt(r['spearman_low'])} to {fmt(r['spearman_high'])} |")
        lines.extend(["", "![First analyzed cohort](men_top100_free.png)", "", "**Reading this snapshot:** the breaststroke estimates have very small, selected samples. Near-zero correlations involving freestyle cannot be generalized to ordinary swimmers because everyone in this cohort already has an elite freestyle time. The age/date and complete-case checks below show how results change when the sample changes."])
    lines.extend(["", "![Coverage](coverage.png)", "", "## Which other stroke tracks the selection stroke most closely?", "", "These are the largest Spearman coefficients among the three pairs involving the anchor stroke, using the largest fully checked cohort (100 or 200) for each anchor. They are descriptive comparisons within selected groups, not a universal ranking of stroke similarity. See all six pairs in the figure and CSVs.", "", "| Gender | Selected by | Top N | Other stroke | Spearman | Bootstrap 95% interval | Pearson | Paired / cohort |", "|---|---|---:|---|---:|---|---:|---:|"])
    for gender in ("M", "F"):
        for anchor in STROKES:
            candidates = [r for r in rows if r["gender"] == gender and r["anchor_stroke"] == anchor and r["missing_policy"] == "pairwise" and anchor in (r["stroke_a"], r["stroke_b"]) and r["spearman_rho"] is not None]
            if not candidates:
                continue
            largest = max(r["top_n"] for r in candidates)
            r = max((r for r in candidates if r["top_n"] == largest), key=lambda r: r["spearman_rho"])
            other = r["stroke_b"] if r["stroke_a"] == anchor else r["stroke_a"]
            lines.append(f"| {gender} | {anchor} | {r['top_n']} | {other} | {fmt(r['spearman_rho'])} | {fmt(r['spearman_low'])} to {fmt(r['spearman_high'])} | {fmt(r['pearson_r'])} | {r['paired_n']} / {r['cohort_n']} |")
    lines.extend(["", "![Correlations](correlations.png)", "", "## Robustness checks", "", "The CSV includes three policies: all available pairs; swimmers with all four times; pairs whose two PBs were both achieved at age 16+ and within three years of each other. These checks change the sample and do not fully adjust for age or training history.", "", "| Gender | Anchor | Pair | N=100 rho (n) | N=200 rho (n) | Complete rho (n) | Age/date check rho (n) |", "|---|---|---|---|---|---|---|"])
    indexed = {(r["gender"], r["anchor_stroke"], r["top_n"], r["missing_policy"], r["stroke_a"], r["stroke_b"]): r for r in rows}
    for gender in ("M", "F"):
        for anchor in STROKES:
            for a, b in PAIRS:
                if anchor not in (a, b):
                    continue
                latest = 200 if (gender, anchor, 200, "pairwise", a, b) in indexed else 100
                checks = [indexed.get((gender, anchor, top, policy, a, b)) for top, policy in ((100, "pairwise"), (200, "pairwise"), (latest, "complete"), (latest, "age16_and_within3years"))]
                if all(r is None for r in checks):
                    continue
                values = [f"{fmt(r['spearman_rho'])} ({r['paired_n']})" if r is not None else "Pending" for r in checks]
                lines.append(f"| {gender} | {anchor} | {a}/{b} | " + " | ".join(values) + " |")
    ages = [float(r["age_at_swim"]) for r in evidence if r["age_at_swim"]]
    completion_limit = "- All selected profiles were checked; missing secondary PBs now reflect absent/unavailable profile tables or identity conflicts rather than pending requests." if collection["complete"] else "- Profile collection is incomplete and its order was not random. Pair counts and coefficients can change when the remaining secondary PBs are retrieved, especially for women."
    lines.extend(["", "## Interpretation and limitations", "", "- Positive coefficients mean swimmers who are faster in one stroke tend to be faster in the other. Pearson measures a linear relationship in seconds; Spearman measures ranked association and is less sensitive to extreme slow secondary times.", "- The main pairwise population is the union of the four top-200 lists, not every competitive swimmer worldwide. Each pair uses all known matches in that union without selecting on either of the paired strokes.", completion_limit, "- The retained anchor-selected comparison restricts the anchor stroke's time range. Overlapping cohorts and top-N samples are not independent.", "- Complete-case results describe more versatile swimmers with recorded times in every stroke. They can differ from pairwise results because missingness is related to specialization and source coverage.", f"- Of {len(ages):,} best times with a recorded age, {sum(a < 16 for a in ages):,} were achieved before age 16. Lifetime bests may span very different career stages; slow secondary PBs need not reflect current ability.", "- The analysis preserves the provider's official personal-best definition and excludes relay-event rows by exact event name. Profiles do not expose split IDs; split status is unknown, and no independent ruling about credited lead-off/intermediate swims is made.", "- All-time data spans different eras, equipment, training, and recording coverage. It is not a same-season comparison and does not establish causation or training transfer.", f"- Intervals use {replicates:,} paired bootstrap resamples with seed 20260920, reranking ties inside each Spearman resample. They are conditional on the observed data, supplied only for n≥8, unadjusted for multiple comparisons, and do not cover systematic missing-data or selection bias. No p-value claims are made.", "", "## Reproducibility", "", "Run `world_aquatics.py --top 200 --offline --allow-incomplete` to rebuild normalized data from the cache, then `analyze_world_aquatics.py`. `all_swimmers_correlations.csv` is the main pairwise analysis and `all_swimmers_times.csv` is its auditable wide input. `correlations.csv` and `correlations_extended.csv` preserve the anchor-selected analysis. `coverage.csv` contains missingness. The source data directory includes `evidence.csv` with dates, ages, profile IDs, unknown split status and source URLs. `manifest.json` and `analysis_manifest.json` record input hashes and analysis settings.", "", "Sources: [World Aquatics rankings](https://www.worldaquatics.com/swimming/rankings), [public website data endpoint](https://api.worldaquatics.com/fina/rankings/swimming).", ""])
    (OUT / "summary.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error("Use at least 100 bootstrap resamples")
    collection = json.loads((DATA / "collection.json").read_text())
    if collection["errors"] or collection["top_n"] < 200:
        raise ValueError("A complete top-200 collection is required.")
    statuses = {r["swimmer_id"]: r["status"] for r in read_csv(DATA / "profile_status.csv")}
    ranks = read_csv(DATA / "rankings.csv")
    times = read_csv(DATA / "times.csv")
    athletes = read_csv(DATA / "athletes.csv")
    evidence = read_csv(DATA / "evidence.csv")
    eligible = set()
    checked = {}
    for gender in ("M", "F"):
        for anchor in STROKES:
            for top in (100, 200):
                members = [r for r in ranks if r["gender"] == gender and r["stroke"] == anchor and int(r["rank"]) <= top]
                count = sum(statuses[r["swimmer_id"]] != "not_retrieved" for r in members)
                checked[(gender, anchor, top)] = count
                if count == len(members):
                    eligible.add((gender, anchor, top))
    if not eligible:
        raise ValueError("No fully checked cohort is available for analysis yet.")
    analyze(SimpleNamespace(eligible_cohorts=eligible, rankings=[str(DATA / "rankings.csv")], times=str(DATA / "times.csv"), top=[100, 200], output=str(OUT)))
    wide, coverage = read_csv(OUT / "swimmer_times.csv"), read_csv(OUT / "coverage.csv")
    for row in coverage:
        row["profiles_checked"] = checked[(row["gender"], row["anchor_stroke"], int(row["top_n"]))]
    write_csv(OUT / "coverage.csv", list(coverage[0]), coverage)
    rows = enhanced_correlations(wide, evidence, args.bootstrap, eligible)
    base = read_csv(OUT / "correlations.csv")
    indexed = {(r["gender"], r["anchor_stroke"], str(r["top_n"]), r["missing_policy"], r["stroke_a"], r["stroke_b"]): r for r in rows}
    for original in base:
        key = tuple(original[k] for k in ("gender", "anchor_stroke", "top_n", "missing_policy", "stroke_a", "stroke_b"))
        extended = indexed[key]
        for metric in ("pearson_r", "spearman_rho"):
            if original[metric] and not np.isclose(float(original[metric]), extended[metric], atol=1e-10):
                raise ValueError("Independent correlation calculations disagree.")
    write_csv(OUT / "correlations_extended.csv", list(rows[0]), rows)
    all_wide, all_rows = all_swimmer_correlations(times, evidence, athletes, statuses, args.bootstrap)
    if len(all_wide) != collection["swimmers"] or len({(r["gender"], r["swimmer_id"]) for r in all_wide}) != len(all_wide):
        raise ValueError("All-swimmer analysis does not match the collected athlete universe.")
    write_csv(OUT / "all_swimmers_times.csv", list(all_wide[0]), all_wide)
    write_csv(OUT / "all_swimmers_correlations.csv", list(all_rows[0]), all_rows)
    plot_all_swimmers(all_rows)
    plot_correlations(rows)
    plot_coverage(coverage)
    plot_first_cohort(rows)
    report(rows, all_rows, coverage, evidence, wide, collection, args.bootstrap)
    manifest = {"bootstrap_replicates": args.bootstrap, "seed": 20260920, "primary_population": "all unique swimmers in any top-200 stroke list", "eligible_cohorts": sorted(eligible), "input_hashes": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (DATA / "rankings.csv", DATA / "times.csv", DATA / "athletes.csv", DATA / "evidence.csv", DATA / "collection.json", DATA / "profile_status.csv", Path(__file__))}, "numpy": np.__version__, "matplotlib": matplotlib.__version__}
    (OUT / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2))
    if not collection["complete"]:
        target = OUT / "report.md"
        target.write_text("**INCOMPLETE COLLECTION:** Only fully checked cohorts are included below. See [summary.md](summary.md) for source coverage and pending cohorts.\n\n" + target.read_text())
    print(f"Study report and figures: {OUT / 'summary.md'}")


if __name__ == "__main__":
    main()
