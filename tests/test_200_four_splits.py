"""Synthetic checks for four-quarter pacing ratios."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swimresearch.analysis.analyze_200_four_splits import cell_profiles, normalized_quarters
from swimresearch.analysis.analyze_200_split_ratios import selected_200_races, validated_200_quarters


def race(swimmer: str, quarters: tuple[float, float, float, float]) -> dict:
    cumulative = np.cumsum(quarters)
    return {
        "series": "2026-summer", "course": "L", "distance": "200", "stroke": "free",
        "gender": "F", "age": "14", "swimmer_id": swimmer, "round": "prelim",
        "time_seconds": str(cumulative[-1]),
        "split_times_seconds": json.dumps([
            {"distance": 2 * index, "time_seconds": float(value)}
            for index, value in enumerate(cumulative, 1)
        ]),
    }


class FourSplitTests(unittest.TestCase):
    def test_cumulative_splits_become_four_50s_and_normalize(self):
        selected = selected_200_races([race("synthetic", (28, 32, 33, 35))], "LCM prelim")
        self.assertEqual(selected[0]["quarters"], (28, 32, 33, 35))
        np.testing.assert_allclose(normalized_quarters(selected[0]), (0.875, 1, 1.03125, 1.09375))
        self.assertAlmostEqual(sum(normalized_quarters(selected[0])), 4)

    def test_invalid_cumulative_splits_are_excluded(self):
        invalid = race("synthetic", (28, 32, 33, 35))
        invalid["time_seconds"] = "129"
        self.assertIsNone(validated_200_quarters(invalid))

    def test_official_finish_is_used_when_checkpoint_differs_slightly(self):
        valid = race("synthetic", (28, 32, 33, 35))
        valid["time_seconds"] = "128.02"
        quarters = validated_200_quarters(valid)
        self.assertAlmostEqual(sum(quarters), 128.02)
        self.assertAlmostEqual(quarters[-1], 35.02)

    def test_fast_profile_is_compared_to_middle_group_in_cell(self):
        rows = []
        for index in range(16):
            quarters = (28 + index, 32 + index, 33 + index, 35 + index)
            rows.extend(selected_200_races([race(f"synthetic-{index}", quarters)], "LCM prelim"))
        fast, middle, differences = cell_profiles(rows)
        self.assertEqual(fast.shape, (4, 4))
        self.assertEqual(middle.shape[1], 4)
        np.testing.assert_allclose(differences, fast - np.median(middle, axis=0))


if __name__ == "__main__":
    unittest.main()
