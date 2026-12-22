"""Synthetic checks for validated split and paired-race calculations."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swimresearch.analysis.analyze_illinois_pacing import (
    cross_meet_records, fade_points, prelim_records, unique_prelim_final_pairs,
    validated_halves,
)


def race(meet, round_name, first, total, date="2026-07-01"):
    return {
        "swimmer_id": "synthetic", "meet_id": meet, "course": "Y", "gender": "F",
        "stroke": "free", "distance": "100", "event_age_min": "13", "event_age_max": "14",
        "round": round_name, "date": date, "age": "13", "time_seconds": str(total),
        "split_times_seconds": json.dumps([
            {"distance": 2, "time_seconds": first},
            {"distance": 4, "time_seconds": total},
        ]),
    }


class IllinoisPacingTests(unittest.TestCase):
    def test_split_validation_and_fade_sign(self):
        row = race("one", "prelim", 30, 63)
        self.assertEqual(validated_halves(row), (30, 33))
        self.assertGreater(fade_points(30, 33), 0)
        self.assertIsNone(validated_halves({**row, "time_seconds": "62"}))
        self.assertIsNone(validated_halves({**row, "split_times_seconds": json.dumps([
            {"distance": 2, "time_seconds": 30}, {"distance": 4, "time_seconds": 29},
        ])}))

    def test_prelim_final_requires_unambiguous_matching(self):
        prelim = race("one", "prelim", 30, 63)
        final = race("one", "finals", 29, 61)
        pairs = unique_prelim_final_pairs([prelim, final])
        self.assertEqual(len(pairs), 1)
        record = prelim_records(pairs)[0]
        self.assertGreater(record["time_gain_percent"], 0)
        self.assertGreater(record["first_gain_percent"], 0)
        self.assertEqual(unique_prelim_final_pairs([prelim, prelim, final]), [])

    def test_cross_meet_is_same_event_year_and_uses_one_race_per_meet(self):
        first = race("one", "finals", 30, 62)
        second = race("two", "finals", 30, 60, date="2026-08-01")
        records = cross_meet_records([first, second])
        self.assertEqual(len(records), 1)
        self.assertTrue(records[0]["same_round"])
        self.assertLess(records[0]["fade_change_points"], 0)
        self.assertEqual(cross_meet_records([first, {**second, "date": "2025-08-01"}]), [])


if __name__ == "__main__":
    unittest.main()
