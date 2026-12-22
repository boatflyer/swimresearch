"""Synthetic checks for within-race split evenness."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swimresearch.analysis.analyze_200_evenness import cell_comparison, split_cv


def result(swimmer: int, quarters: tuple[float, float, float, float]) -> dict:
    return {"swimmer_id": f"synthetic-{swimmer}", "time": sum(quarters), "quarters": quarters}


class EvennessTests(unittest.TestCase):
    def test_equal_splits_have_zero_cv(self):
        row = result(0, (30, 30, 30, 30))
        self.assertEqual(split_cv(row, "all_four"), 0)
        self.assertEqual(split_cv(row, "last_three"), 0)

    def test_start_can_create_four_split_unevenness_without_late_unevenness(self):
        row = result(0, (25, 30, 30, 30))
        self.assertGreater(split_cv(row, "all_four"), 0)
        self.assertEqual(split_cv(row, "last_three"), 0)

    def test_matched_comparison_uses_time_rank_and_middle_median(self):
        rows = []
        for index in range(16):
            if index < 4:
                quarters = tuple([25 + index] * 4)
            else:
                quarters = (30 + index, 31 + index, 32 + index, 33 + index)
            rows.append(result(index, quarters))
        fast, middle, differences = cell_comparison(rows, "all_four")
        self.assertEqual(len(fast), 4)
        self.assertTrue(all(value == 0 for value in fast))
        self.assertTrue(all(value < 0 for value in differences))
        self.assertGreater(min(middle), 0)


if __name__ == "__main__":
    unittest.main()
