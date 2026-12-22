"""Synthetic checks for the 200-race split-ratio peer comparison."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swimresearch.analysis.analyze_200_split_ratios import age_cells, cell_comparison, selected_200_races


def result(swimmer, round_name, front, back):
    total = front + back
    return {
        "series": "2026-summer", "course": "L", "distance": "200", "stroke": "free",
        "gender": "F", "age": "14", "swimmer_id": swimmer, "round": round_name,
        "time_seconds": str(total),
        "split_times_seconds": json.dumps([
            {"distance": 2, "time_seconds": front / 2},
            {"distance": 4, "time_seconds": front},
            {"distance": 6, "time_seconds": front + back / 2},
            {"distance": 8, "time_seconds": total},
        ]),
    }


class SplitRatioTests(unittest.TestCase):
    def test_lcm_prelim_does_not_take_a_faster_final(self):
        races = [result("synthetic", "prelim", 60, 66), result("synthetic", "finals", 58, 63)]
        self.assertEqual(selected_200_races(races, "LCM prelim")[0]["time"], 126)
        self.assertEqual(selected_200_races(races, "LCM all-best")[0]["time"], 121)

    def test_fast_quartile_compared_with_middle_time_ratio(self):
        rows = []
        for index in range(16):
            front = 60 + index
            back = front * (1.04 if index < 4 else 1.10)
            rows.append({"swimmer_id": f"synthetic-{index}", "course": "L", "stroke": "free",
                         "sex": "F", "age": 14, "front": front, "back": back,
                         "time": front + back, "ratio": back / front})
        self.assertEqual(len(age_cells(rows)), 1)
        comparisons, detail = cell_comparison(rows)
        self.assertEqual(detail["fast_swimmers"], 4)
        self.assertLess(detail["fast_vs_middle_ratio_percent"], 0)
        self.assertTrue(all(row["ratio_vs_middle_pct"] < 0 for row in comparisons))
        self.assertEqual(age_cells(rows[:-1]), {})


if __name__ == "__main__":
    unittest.main()
