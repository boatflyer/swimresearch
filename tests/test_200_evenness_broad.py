"""Synthetic checks for the broadened HY3 pacing analysis."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swimresearch.analysis.analyze_200_evenness_broad import analysis_cells, choose, meet_class, normalized_meet_name, season_from_month


def row(swimmer: int, meet_id: str, round_name: str, time: float) -> dict:
    return {
        "swimmer_id": f"synthetic-{swimmer}", "meet_id": meet_id, "round": round_name,
        "time": time, "year": 2025, "season": "summer", "course": "Y",
        "meet_class": "regional", "stroke": "free", "sex": "F", "age": 14,
        "quarters": (time / 4,) * 4,
    }


class BroadEvennessTests(unittest.TestCase):
    def test_prelim_is_preferred_over_a_faster_final(self):
        selected = {}
        key = ("synthetic-meet", "synthetic-swimmer", "free")
        choose(selected, key, row(1, "synthetic-meet", "finals", 119))
        choose(selected, key, row(1, "synthetic-meet", "prelim", 120))
        self.assertEqual(selected[key][1]["round"], "prelim")

    def test_season_class_uses_small_regional_meets_without_mixing_seasons(self):
        meets = {
            "synthetic-a": [row(index, "synthetic-a", "finals", 120 + index) for index in range(10)],
            "synthetic-b": [row(index + 10, "synthetic-b", "finals", 130 + index) for index in range(10)],
        }
        self.assertEqual(len(analysis_cells(meets, "within_meet")), 0)
        self.assertEqual(len(analysis_cells(meets, "season_class")), 1)
        meets["synthetic-b"] = [{**item, "season": "winter"} for item in meets["synthetic-b"]]
        self.assertEqual(len(analysis_cells(meets, "season_class")), 0)

    def test_meet_name_normalization_and_class(self):
        self.assertEqual(normalized_meet_name("2025 SC-Illinois Senior Champs"),
                         normalized_meet_name("2025 SC Illinois Senior Champs"))
        self.assertEqual(meet_class("2025 SC Illinois Senior Championships"), "illinois_championship")
        self.assertEqual(meet_class("2026 Summer Regional"), "regional")
        self.assertEqual(season_from_month(11), "fall")


if __name__ == "__main__":
    unittest.main()
