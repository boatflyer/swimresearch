"""Join copied sailboat results to official Illinois HY3 swimmer histories."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import UTC, date, datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from swimresearch.illinois_results import DATA as ILLINOIS_DATA
from swimresearch.illinois_identity import build_identity_resolver
from swimresearch.analysis.analyze_ranked_strokes import ROOT, read_csv, write_csv


DATA = ROOT / "data/longitudinal"
OUT = ROOT / "output/illinois_longitudinal"
SOURCES = DATA / "source_copies"
APP_DB = SOURCES / "sailboat_swimresults.sqlite"
LEGACY_DB = SOURCES / "sailboat_fmc_swimcloud.sqlite"
LEGACY_CSV = SOURCES / "sailboat_fmc_swim_times.csv"
HY3_CROSSWALK_DB = SOURCES / "sailboat_hy3_swimmers.sqlite"
STROKES = {"1": "free", "2": "back", "3": "breast", "4": "fly"}
RESULT_FIELDS = [
    "swimmer_id", "gender", "birth_year", "date", "year", "age", "course",
    "distance", "stroke", "time_seconds", "source", "source_meet_id",
]
BEST_FIELDS = RESULT_FIELDS
CHANGE_FIELDS = [
    "scope", "swimmer_id", "gender", "course", "distance", "stroke",
    "first_year", "last_year", "year_gap", "first_age", "last_age", "age_change",
    "first_time_seconds", "last_time_seconds", "percent_faster",
    "first_source", "last_source",
]
SUMMARY_FIELDS = [
    "scope", "gender", "course", "distance", "stroke", "paired_n",
    "median_percent_faster", "percent_faster_q1", "percent_faster_q3",
    "median_low", "median_high", "percent_improved", "median_age_change",
    "median_year_gap",
]


def read_only(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    connection.execute("PRAGMA query_only=ON")
    return connection


def file_hash(path: Path) -> str:
    from swimresearch.research_storage import stored, digest as table_digest
    if path.suffix == ".csv" and stored(path):
        return table_digest(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def integer(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parsed_date(value) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def age_at(birthday, meet_date) -> int | None:
    birthday, meet_date = parsed_date(birthday), parsed_date(meet_date)
    if birthday is None or meet_date is None:
        return None
    return meet_date.year - birthday.year - ((meet_date.month, meet_date.day) < (birthday.month, birthday.day))


def name_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (value or "").casefold())


def official_resolver():
    collection = json.loads((ILLINOIS_DATA / "collection.json").read_text())
    sources = []
    for archive in collection["archives"]:
        path = ILLINOIS_DATA / "cache/parsed_hy3" / f"{archive['meet_id']}.hy3"
        if not path.exists():
            path = ILLINOIS_DATA / "source_copies" / archive["name"]
        sources.append((archive["meet_id"], int(archive["series"][:4]), path))
    return build_identity_resolver(sources), collection


def accepted_result(swimmer_id, gender, birthday_year, meet_date, age, course, distance, stroke, seconds, source, meet_id) -> dict | None:
    when = parsed_date(meet_date)
    distance = integer(distance)
    try:
        seconds = float(seconds)
    except (TypeError, ValueError):
        return None
    if when is None or gender not in {"M", "F"} or course not in {"Y", "L", "S"}:
        return None
    if distance is None or distance <= 0 or stroke not in STROKES.values() or not np.isfinite(seconds) or seconds <= 0:
        return None
    age = integer(age)
    if age is not None and not 5 <= age <= 100:
        age = None
    return {
        "swimmer_id": swimmer_id, "gender": gender, "birth_year": birthday_year,
        "date": when.isoformat(), "year": when.year, "age": age if age is not None else "",
        "course": course, "distance": distance, "stroke": stroke,
        "time_seconds": round(seconds, 3), "source": source, "source_meet_id": str(meet_id),
    }


def official_results(profiles: dict[str, dict]) -> list[dict]:
    results = []
    for row in read_csv(ILLINOIS_DATA / "times.csv"):
        person = profiles.get(row["swimmer_id"])
        if person is None:
            continue
        result = accepted_result(
            row["swimmer_id"], row["gender"], person["birth_year"], row["date"],
            row["age"], row["course"], row["distance"], row["stroke"],
            row["time_seconds"], "official_hy3", row["meet_id"],
        )
        if result is not None:
            results.append(result)
    return results


def link_app(app: sqlite3.Connection, resolver, profiles: dict[str, dict]) -> tuple[dict[int, str], dict]:
    candidates: dict[int, set[str]] = defaultdict(set)
    registration_matches = set()
    profile_matches = set()
    for athlete_id, registration in app.execute(
        "SELECT athlete_id, value FROM athlete_identifiers WHERE kind='usa_swimming'"
    ):
        swimmer_id = resolver.id_for_registration(registration)
        if swimmer_id:
            candidates[athlete_id].add(swimmer_id)
            registration_matches.add(athlete_id)
    for athlete_id, first, last, birthday, gender in app.execute(
        """SELECT ca.athlete_id, p.first_name, p.last_name,
                  COALESCE(p.birth_date, a.birth_date), a.gender
           FROM athlete_profiles p
           JOIN club_athletes ca ON ca.club_id=p.club_id AND ca.swimmer_id=p.swimmer_id
           JOIN athletes a ON a.athlete_id=ca.athlete_id
           WHERE ca.athlete_id IS NOT NULL"""
    ):
        swimmer_id = resolver.id_for_profile(first, last, birthday, gender)
        if swimmer_id:
            candidates[athlete_id].add(swimmer_id)
            profile_matches.add(athlete_id)
    conflicts = {athlete_id for athlete_id, matches in candidates.items() if len(matches) > 1}
    app_people = {
        athlete_id: (gender, birthday)
        for athlete_id, gender, birthday in app.execute("SELECT athlete_id, gender, birth_date FROM athletes")
    }
    linked = {}
    demographic_conflicts = 0
    for athlete_id, matches in candidates.items():
        if len(matches) != 1:
            continue
        swimmer_id = next(iter(matches))
        gender, birthday = app_people.get(athlete_id, (None, None))
        expected = profiles[swimmer_id]
        if gender != expected["gender"] or (birthday and str(birthday)[:4] != expected["birth_year"]):
            demographic_conflicts += 1
            continue
        linked[athlete_id] = swimmer_id
    result_people = {row[0] for row in app.execute("SELECT DISTINCT athlete_id FROM result_facts")}
    return linked, {
        "registration_matches": len(registration_matches),
        "exact_profile_matches": len(profile_matches),
        "conflicting_app_links_excluded": len(conflicts),
        "demographic_conflicts_excluded": demographic_conflicts,
        "linked_app_athletes": len(linked),
        "linked_app_athletes_with_results": len(result_people & linked.keys()),
    }


def app_results(app: sqlite3.Connection, linked: dict[int, str], profiles: dict[str, dict]) -> list[dict]:
    results = []
    query = """SELECT rf.athlete_id, cm.start_date, rf.swimmer_age, rf.event_course,
                      rf.event_distance, rf.event_stroke, rf.num_legs,
                      rf.time_seconds, cm.canonical_meet_id, a.birth_date
               FROM result_facts rf
               JOIN canonical_meets cm ON cm.canonical_meet_id=rf.canonical_meet_id
               JOIN athletes a ON a.athlete_id=rf.athlete_id"""
    for athlete_id, meet_date, recorded_age, course, distance, stroke_code, legs, seconds, meet_id, birthday in app.execute(query):
        swimmer_id = linked.get(athlete_id)
        if swimmer_id is None or integer(legs) != 1:
            continue
        stroke = STROKES.get(str(stroke_code))
        age = integer(recorded_age)
        inferred_age = age_at(birthday, meet_date)
        if inferred_age is not None and (age is None or abs(age - inferred_age) > 1):
            age = inferred_age
        person = profiles[swimmer_id]
        result = accepted_result(
            swimmer_id, person["gender"], person["birth_year"], meet_date,
            age, course, distance, stroke, seconds, "sailboat_app", meet_id,
        )
        if result is not None:
            results.append(result)
    return results


def link_legacy(legacy: sqlite3.Connection, crosswalk: sqlite3.Connection, app: sqlite3.Connection,
                app_linked: dict[int, str], resolver, profiles: dict[str, dict]) -> tuple[dict[int, str], dict[int, str], dict, list[tuple]]:
    source_rows = legacy.execute(
        """SELECT r.swimmer_id, sm.meet_date, r.swimmer_age, r.event_course,
                  r.event_distance, r.event_stroke, r.num_legs, r.time_seconds,
                  r.flags, r.meet_id
           FROM results r
           JOIN swimmer_meets sm ON sm.swimmer_id=r.swimmer_id AND sm.meet_id=r.meet_id"""
    ).fetchall()
    legacy_people = {
        fmc_id: (name, str(gender).upper())
        for fmc_id, name, gender in legacy.execute("SELECT swimmer_id, name, gender FROM swimmers")
    }
    direct: dict[int, set[str]] = defaultdict(set)
    direct_birthdays: dict[int, set[str]] = defaultdict(set)
    invalid_crosswalk_birthdays = 0
    for fmc_id, registration, gender, first, last, fmc_name, stored_birthday in crosswalk.execute(
        "SELECT fmc_swimmer_id, usaswimming_id, gender, first_name, last_name, fmc_name, dob FROM hy3_members"
    ):
        if parsed_date(stored_birthday) is None or not 1900 <= int(str(stored_birthday)[:4]) <= 2026:
            invalid_crosswalk_birthdays += 1
        swimmer_id = resolver.id_for_registration(registration)
        if swimmer_id is None or not fmc_id or not str(fmc_id).isdigit():
            continue
        fmc_id = int(fmc_id)
        legacy_name, legacy_gender = legacy_people.get(fmc_id, ("", ""))
        expected_name = name_token(f"{first} {last}")
        matching_profiles = {
            birthday for given, family, birthday, sex in resolver.profiles_for_registration(registration)
            if name_token(f"{given} {family}") == expected_name
            and expected_name == name_token(fmc_name) == name_token(legacy_name)
            and sex == str(gender).upper() == legacy_gender == profiles[swimmer_id]["gender"]
        }
        if len(matching_profiles) != 1:
            continue
        direct[fmc_id].add(swimmer_id)
        direct_birthdays[fmc_id].update(matching_profiles)

    app_names: dict[tuple[str, str], set[tuple[int, str]]] = defaultdict(set)
    for athlete_id, name, gender, birthday in app.execute(
        "SELECT athlete_id, name, gender, birth_date FROM athletes"
    ):
        app_names[(name_token(name), str(gender).upper())].add((athlete_id, birthday))
    ages_by_legacy: dict[int, list[tuple[date, int]]] = defaultdict(list)
    for fmc_id, meet_date, age, *_ in source_rows:
        when, number = parsed_date(meet_date), integer(age)
        if when and number is not None:
            ages_by_legacy[fmc_id].append((when, number))

    name_and_age: dict[int, str] = {}
    name_birthdays: dict[int, str] = {}
    for fmc_id, name, gender in legacy.execute("SELECT swimmer_id, name, gender FROM swimmers"):
        candidates = app_names[(name_token(name), str(gender).upper())]
        if len({athlete_id for athlete_id, _ in candidates}) != 1:
            continue
        athlete_id, birthday = next(iter(candidates))
        swimmer_id = app_linked.get(athlete_id)
        if swimmer_id is None or parsed_date(birthday) is None:
            continue
        evidence = ages_by_legacy[fmc_id]
        if len(evidence) < 2:
            continue
        differences = [reported - age_at(birthday, when) for when, reported in evidence]
        if 0 in differences and all(abs(difference) <= 1 for difference in differences):
            name_and_age[fmc_id] = swimmer_id
            name_birthdays[fmc_id] = str(birthday)[:10]

    linked = {}
    birthdays = {}
    conflicts = 0
    for fmc_id in set(direct) | set(name_and_age):
        matches = direct.get(fmc_id, set()) | ({name_and_age[fmc_id]} if fmc_id in name_and_age else set())
        if len(matches) != 1:
            conflicts += 1
            continue
        swimmer_id = next(iter(matches))
        if legacy_people.get(fmc_id, (None, None))[1] != profiles[swimmer_id]["gender"]:
            conflicts += 1
            continue
        candidate_birthdays = direct_birthdays.get(fmc_id, set()) | ({name_birthdays[fmc_id]} if fmc_id in name_birthdays else set())
        if len(candidate_birthdays) != 1:
            conflicts += 1
            continue
        linked[fmc_id] = swimmer_id
        birthdays[fmc_id] = next(iter(candidate_birthdays))
    result_people = {row[0] for row in source_rows}
    return linked, birthdays, {
        "crosswalk_rows_with_invalid_stored_birthdays": invalid_crosswalk_birthdays,
        "direct_hy3_crosswalk_matches": len(direct),
        "exact_name_and_age_matches": len(name_and_age),
        "conflicting_or_inconsistent_legacy_links_excluded": conflicts,
        "linked_legacy_swimmers": len(linked),
        "linked_legacy_swimmers_with_results": len(result_people & linked.keys()),
    }, source_rows


def legacy_results(source_rows: list[tuple], linked: dict[int, str], birthdays: dict[int, str], profiles: dict[str, dict]) -> list[dict]:
    results = []
    for fmc_id, meet_date, age, course, distance, stroke_code, legs, seconds, flags, meet_id in source_rows:
        swimmer_id = linked.get(fmc_id)
        flag_set = {item.strip().upper() for item in (flags or "").split(",")}
        if swimmer_id is None or integer(legs) != 1 or flag_set & {"X", "R"}:
            continue
        person = profiles[swimmer_id]
        verified_age = age_at(birthdays[fmc_id], meet_date)
        result = accepted_result(
            swimmer_id, person["gender"], person["birth_year"], meet_date,
            verified_age, course, distance, STROKES.get(str(stroke_code)), seconds,
            "sailboat_legacy", meet_id,
        )
        if result is not None:
            results.append(result)
    return results


def deduplicate_cross_source_races(results: list[dict]) -> tuple[list[dict], dict]:
    """Retain the best sourced copy of an identical dated race result."""
    priority = {"official_hy3": 0, "sailboat_app": 1, "sailboat_legacy": 2}
    race_key = lambda row: (
        row["swimmer_id"], row["date"], row["course"], row["distance"],
        row["stroke"], row["time_seconds"],
    )
    best_priority = {}
    sources_by_key: dict[tuple, set[str]] = defaultdict(set)
    for row in results:
        key = race_key(row)
        best_priority[key] = min(best_priority.get(key, priority[row["source"]]), priority[row["source"]])
        sources_by_key[key].add(row["source"])
    deduplicated = [row for row in results if priority[row["source"]] == best_priority[race_key(row)]]
    removed = Counter(row["source"] for row in results if priority[row["source"]] != best_priority[race_key(row)])
    return deduplicated, {
        "cross_source_duplicate_races": sum(len(sources) > 1 for sources in sources_by_key.values()),
        "cross_source_rows_removed": sum(removed.values()),
        "removed_by_source": dict(removed),
        "retained_rows": len(deduplicated),
    }


def annual_bests(results: list[dict]) -> list[dict]:
    best = {}
    for row in results:
        key = (row["swimmer_id"], row["year"], row["course"], row["distance"], row["stroke"])
        if key not in best or row["time_seconds"] < best[key]["time_seconds"]:
            best[key] = row
    return sorted(best.values(), key=lambda row: (row["swimmer_id"], row["year"], row["course"], row["distance"], row["stroke"]))


def matched_changes(scope: str, bests: list[dict]) -> list[dict]:
    histories: dict[tuple, list[dict]] = defaultdict(list)
    for row in bests:
        histories[(row["swimmer_id"], row["gender"], row["course"], row["distance"], row["stroke"])].append(row)
    changes = []
    for (swimmer_id, gender, course, distance, stroke), history in histories.items():
        history.sort(key=lambda row: row["year"])
        first, last = history[0], history[-1]
        gap = last["year"] - first["year"]
        if gap < 5:
            continue
        first_age, last_age = first["age"], last["age"]
        changes.append({
            "scope": scope, "swimmer_id": swimmer_id, "gender": gender,
            "course": course, "distance": distance, "stroke": stroke,
            "first_year": first["year"], "last_year": last["year"], "year_gap": gap,
            "first_age": first_age, "last_age": last_age,
            "age_change": last_age - first_age if first_age != "" and last_age != "" else "",
            "first_time_seconds": first["time_seconds"], "last_time_seconds": last["time_seconds"],
            "percent_faster": 100 * (first["time_seconds"] - last["time_seconds"]) / first["time_seconds"],
            "first_source": first["source"], "last_source": last["source"],
        })
    return sorted(changes, key=lambda row: (row["scope"], row["gender"], row["course"], row["distance"], row["stroke"], row["swimmer_id"]))


def summarize(changes: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in changes:
        grouped[(row["scope"], row["gender"], row["course"], row["distance"], row["stroke"])].append(row)
    rng = np.random.default_rng(20260926)
    output = []
    for (scope, gender, course, distance, stroke), rows in sorted(grouped.items()):
        values = np.asarray([row["percent_faster"] for row in rows], dtype=float)
        low = high = None
        if len(values) >= 10:
            sampled = rng.choice(values, size=(2000, len(values)), replace=True)
            low, high = map(float, np.quantile(np.median(sampled, axis=1), [0.025, 0.975]))
        ages = [row["age_change"] for row in rows if row["age_change"] != ""]
        output.append({
            "scope": scope, "gender": gender, "course": course,
            "distance": distance, "stroke": stroke, "paired_n": len(rows),
            "median_percent_faster": float(np.median(values)),
            "percent_faster_q1": float(np.quantile(values, 0.25)),
            "percent_faster_q3": float(np.quantile(values, 0.75)),
            "median_low": low if low is not None else "",
            "median_high": high if high is not None else "",
            "percent_improved": 100 * float(np.mean(values > 0)),
            "median_age_change": float(np.median(ages)) if ages else "",
            "median_year_gap": float(np.median([row["year_gap"] for row in rows])),
        })
    return output


def chart(summary: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    strokes = ["free", "back", "breast", "fly"]
    colors = {"F": "#c05b8c", "M": "#3274a1"}
    for gender, offset in (("F", -0.11), ("M", 0.11)):
        rows = {(row["stroke"]): row for row in summary if row["scope"] == "enriched" and row["course"] == "Y" and row["distance"] == 100 and row["gender"] == gender}
        selected = [rows.get(stroke) for stroke in strokes]
        x = np.arange(4) + offset
        y = [row["median_percent_faster"] if row else np.nan for row in selected]
        lower = [row["median_percent_faster"] - row["median_low"] if row and row["median_low"] != "" else 0 for row in selected]
        upper = [row["median_high"] - row["median_percent_faster"] if row and row["median_high"] != "" else 0 for row in selected]
        ax.errorbar(x, y, yerr=[lower, upper], fmt="o", capsize=4, linewidth=1.6, color=colors[gender], label="Girls/women" if gender == "F" else "Boys/men")
        for xpos, row in zip(x, selected):
            if row:
                ax.annotate(f"n={row['paired_n']}", (xpos, row["median_percent_faster"]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(np.arange(4), ["Freestyle", "Backstroke", "Breaststroke", "Butterfly"])
    ax.set_ylabel("Median change in annual best (%)")
    ax.set_title("100-yard results across five or more years")
    ax.axhline(0, color="#777777", linewidth=0.8)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "100y_progress.png", dpi=170)
    plt.close(fig)


def report(summary: list[dict], official_bests: list[dict], enriched_bests: list[dict], metrics: dict) -> str:
    lookup = {(row["scope"], row["gender"], row["course"], row["distance"], row["stroke"]): row for row in summary}
    official_years: dict[str, set[int]] = defaultdict(set)
    enriched_years: dict[str, set[int]] = defaultdict(set)
    for row in official_bests:
        official_years[row["swimmer_id"]].add(row["year"])
    for row in enriched_bests:
        enriched_years[row["swimmer_id"]].add(row["year"])
    official_long = sum(max(years) - min(years) >= 5 for years in official_years.values())
    enriched_long = sum(max(years) - min(years) >= 5 for years in enriched_years.values())
    lines = [
        "# Illinois swimmer histories",
        "",
        f"Across the linked result files, **{enriched_long:,} swimmers** have timed results spanning at least five calendar years ({official_long:,} in the official HY3 files alone). The comparison below uses a swimmer's fastest individual result in the same stroke, distance, and pool course in their first and last available years, with at least five years between them.",
        "",
        f"The recent end includes {metrics['included_app_rows']:,} linked result rows from the copied sailboat application database and {metrics['included_legacy_rows']:,} from its archived Swimcloud database. {metrics['app_linkage']['linked_app_athletes_with_results']:,} application swimmers and {metrics['legacy_linkage']['linked_legacy_swimmers_with_results']:,} archived Swimcloud swimmers could be linked to the Illinois result cohort with the stated identity checks. Before analysis, {metrics['deduplication']['cross_source_rows_removed']:,} exact cross-source repeats of the same swimmer, date, event, and time were removed, preferring official HY3, then the application, then archived Swimcloud. Identical same-source times at different meets are retained. Annual bests select one time per swimmer, year, course, distance, and stroke.",
        "",
        "## 100-yard change over five or more years",
        "",
        "Positive percentages mean the latest annual best was faster. The table reports medians across matched swimmers, with bootstrap intervals for the enriched sample.",
        "",
        "| Sex | Stroke | HY3-only n | HY3-only median faster | Enriched n | Enriched median faster | Enriched 95% interval | Median age change |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for gender in ("F", "M"):
        for stroke in ("free", "back", "breast", "fly"):
            old = lookup.get(("official_hy3", gender, "Y", 100, stroke))
            new = lookup.get(("enriched", gender, "Y", 100, stroke))
            if new is None:
                continue
            old_n = old["paired_n"] if old else 0
            old_median = f"{old['median_percent_faster']:.1f}%" if old else "—"
            interval = f"{new['median_low']:.1f}% to {new['median_high']:.1f}%" if new["median_low"] != "" else "—"
            age_change = f"{new['median_age_change']:.0f} years" if new["median_age_change"] != "" else "—"
            lines.append(f"| {gender} | {stroke} | {old_n} | {old_median} | {new['paired_n']} | {new['median_percent_faster']:.1f}% | {interval} | {age_change} |")
    lines.extend([
        "",
        "![Median 100-yard progress](100y_progress.png)",
        "",
        "## Linkage and interpretation",
        "",
        f"The HY3 collector links older and newer registration IDs through exact first name, last name, full birth date, and meet sex when unique. It left {metrics['identity_resolution']['ambiguous_exact_profiles_not_linked']} ambiguous name/birth-date combinations unlinked. Sailboat application athletes were joined by registration ID or exact profile; {metrics['app_linkage']['conflicting_app_links_excluded']} conflicting candidate links were excluded. Archived Swimcloud swimmers were joined through {metrics['legacy_linkage']['direct_hy3_crosswalk_matches']} crosswalk IDs validated against original HY3 names and sex, or a unique application name/sex match checked against age at multiple dated swims; {metrics['legacy_linkage']['conflicting_or_inconsistent_legacy_links_excluded']} conflicting or inconsistent links were excluded. All {metrics['legacy_linkage']['crosswalk_rows_with_invalid_stored_birthdays']} stored crosswalk birth dates were invalid, so ages use original HY3 or application birth dates instead. Names, exact birth dates, and raw registration IDs stay out of normalized exports.",
        "",
        "These are selected meet participants. Most early results come from regional championships, while recent records include senior championships and club history. Swimmers had more chances to set a recent best in the additional sailboat data. The large time drops largely reflect growth from childhood into later teen years, plus selection and competition differences. They do not measure a training effect or represent every Illinois Swimming member. No race, ethnicity, or socioeconomic fields are present.",
        "",
        "The complete year-by-year bests, paired swimmer changes, group summaries, and source hashes are in this output directory and its manifest. Older HY3 files came from [Illinois Swimming's championship archive](https://www.gomotionapp.com/team/ilslsc/page/events/previous-championship-meets).",
    ])
    return "\n".join(lines) + "\n"


def main() -> int:
    resolver, collection = official_resolver()
    profiles = {row["swimmer_id"]: row for row in read_csv(ILLINOIS_DATA / "athletes.csv")}
    official = official_results(profiles)
    with closing(read_only(APP_DB)) as app, closing(read_only(LEGACY_DB)) as legacy, closing(read_only(HY3_CROSSWALK_DB)) as crosswalk:
        app_linked, app_metrics = link_app(app, resolver, profiles)
        app_rows = app_results(app, app_linked, profiles)
        legacy_linked, legacy_birthdays, legacy_metrics, legacy_source = link_legacy(legacy, crosswalk, app, app_linked, resolver, profiles)
        legacy_rows = legacy_results(legacy_source, legacy_linked, legacy_birthdays, profiles)

    enriched, deduplication = deduplicate_cross_source_races(official + app_rows + legacy_rows)
    official_best = annual_bests(official)
    enriched_best = annual_bests(enriched)
    changes = matched_changes("official_hy3", official_best) + matched_changes("enriched", enriched_best)
    summary = summarize(changes)
    DATA.mkdir(parents=True, exist_ok=True, mode=0o700)
    DATA.chmod(0o700)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(DATA / "linked_results.csv", RESULT_FIELDS, enriched)
    write_csv(DATA / "annual_bests_official.csv", BEST_FIELDS, official_best)
    write_csv(DATA / "annual_bests.csv", BEST_FIELDS, enriched_best)
    write_csv(DATA / "matched_changes.csv", CHANGE_FIELDS, changes)
    for name in ("linked_results.csv", "annual_bests_official.csv", "annual_bests.csv", "matched_changes.csv"):
        (DATA / name).chmod(0o600)
    write_csv(OUT / "summary.csv", SUMMARY_FIELDS, summary)
    chart(summary)

    with LEGACY_CSV.open(newline="") as stream:
        legacy_csv_rows = sum(1 for _ in csv.reader(stream)) - 1
    metrics = {
        "created_at": datetime.now(UTC).isoformat(),
        "identity_resolution": collection["identity_resolution"],
        "app_linkage": app_metrics, "legacy_linkage": legacy_metrics,
        "included_official_rows": len(official),
        "included_app_rows": len(app_rows),
        "included_legacy_rows": len(legacy_rows),
        "deduplication": deduplication,
        "official_annual_best_rows": len(official_best),
        "enriched_annual_best_rows": len(enriched_best),
        "paired_change_rows": len(changes),
        "legacy_csv_rows": legacy_csv_rows,
        "source_sha256": {
            "official_times": file_hash(ILLINOIS_DATA / "times.csv"),
            "sailboat_app_db": file_hash(APP_DB),
            "sailboat_legacy_db": file_hash(LEGACY_DB),
            "sailboat_legacy_csv": file_hash(LEGACY_CSV),
            "sailboat_hy3_crosswalk_db": file_hash(HY3_CROSSWALK_DB),
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (OUT / "report.md").write_text(report(summary, official_best, enriched_best, metrics))
    print(f"Saved {len(enriched_best):,} linked annual bests and {len(changes):,} matched long-span comparisons to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
