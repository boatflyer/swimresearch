"""Synthetic checks for the direct evenness/time rank correlation."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swimresearch.analysis.analyze_200_evenness_correlation import pooled_rank_correlation


def cell(base: float, increasing_unevenness: bool) -> list[dict]:
    rows = []
    for index in range(16):
        mean = base + index
        spread = index + 1 if increasing_unevenness else 16 - index
        quarters = (mean - spread / 2, mean, mean, mean + spread / 2)
        rows.append({"time": 4 * mean, "quarters": quarters})
    return rows


class EvennessCorrelationTests(unittest.TestCase):
    def test_positive_means_slower_is_more_uneven(self):
        self.assertGreater(pooled_rank_correlation([cell(40, True)], "all_four"), 0)

    def test_negative_means_faster_is_more_uneven(self):
        self.assertLess(pooled_rank_correlation([cell(40, False)], "all_four"), 0)

    def test_peer_ranks_remove_different_absolute_time_levels(self):
        first = cell(40, True)
        second = cell(100, True)
        self.assertAlmostEqual(pooled_rank_correlation([first, second], "all_four"), 1.0)


if __name__ == "__main__":
    unittest.main()
