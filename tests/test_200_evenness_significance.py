"""Synthetic checks for the stratified permutation test and correction."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swimresearch.analysis.analyze_200_evenness_significance import (
    centered_ranks, correlation_from_ranks, holm_adjust, permutation_p,
    within_meet_cells_by_event,
)


class SignificanceTests(unittest.TestCase):
    def test_perfect_within_cell_association_is_unlikely_when_shuffled(self):
        cell = []
        for index in range(20):
            mean = 40 + index
            spread = index + 1
            cell.append({"time": 4 * mean,
                         "quarters": (mean - spread / 2, mean, mean, mean + spread / 2)})
        ranked = centered_ranks([cell], "all_four")
        self.assertAlmostEqual(correlation_from_ranks(ranked), 1.0)
        self.assertLess(permutation_p(ranked, seed=1, repetitions=499), 0.01)

    def test_holm_adjustment_is_monotone_and_at_least_raw_p(self):
        raw = [0.04, 0.001, 0.02]
        adjusted = holm_adjust(raw)
        self.assertEqual(adjusted, [0.04, 0.003, 0.04])
        self.assertTrue(all(a >= p for a, p in zip(adjusted, raw)))

    def test_within_meet_cells_do_not_pool_two_small_meets(self):
        meets = {
            meet: [{"meet_id": meet, "course": "Y", "stroke": "free", "sex": "F", "age": 14}
                   for _ in range(7)]
            for meet in ("synthetic-a", "synthetic-b")
        }
        self.assertEqual(within_meet_cells_by_event(meets), {})
        meets["synthetic-a"].append(dict(meets["synthetic-a"][0]))
        self.assertEqual(len(within_meet_cells_by_event(meets)[("Y", "free")]), 1)


if __name__ == "__main__":
    unittest.main()
