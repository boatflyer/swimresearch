"""Paths and local HY3 result fields used by Illinois analyses."""

import json

from swimresearch.research_storage import ROOT


DATA = ROOT / "data/illinois_championships"
STROKES = {"A": "free", "B": "back", "C": "breast", "D": "fly"}


def as_text(value) -> str:
    if value is None:
        return ""
    return str(getattr(value, "value", value))


def result_details(entry, round_name: str) -> tuple[str, str, str, str, str]:
    place = getattr(entry, f"{round_name}_overall_place")
    seed_time = entry.seed_time
    seed_course = as_text(entry.seed_course)
    reaction = getattr(entry, f"{round_name}_reaction_time")
    splits = getattr(entry, f"{round_name}_splits") or {}
    split_rows = [
        {"distance": int(distance), "time_seconds": round(float(seconds), 2)}
        for distance, seconds in sorted(splits.items())
        if seconds is not None and float(seconds) > 0
    ]
    return (
        str(place) if place not in (None, "") else "",
        f"{float(seed_time):.2f}" if seed_time and seed_time > 0 else "",
        seed_course,
        f"{float(reaction):.3f}" if reaction is not None and float(reaction) > 0 else "",
        json.dumps(split_rows, separators=(",", ":")) if split_rows else "",
    )
