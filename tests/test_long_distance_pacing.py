"""Small checks for distance split validation and ratio arithmetic."""

import unittest

from swimresearch.analysis.analyze_long_distance_pacing import half_ratio, validated_segments


class LongDistancePacingTests(unittest.TestCase):
    def test_complete_500_sections(self) -> None:
        splits = [{"distance": i, "time_seconds": 30.0 * i} for i in range(1, 11)]
        sections = validated_segments("Y", 500, 300.0, splits)
        self.assertEqual(sections, (30.0,) * 10)
        self.assertAlmostEqual(half_ratio(sections), 1.0)


    def test_reject_incomplete_or_nonmonotone_splits(self) -> None:
        splits = [{"distance": i, "time_seconds": 30.0 * i} for i in range(1, 11)]
        self.assertIsNone(validated_segments("Y", 500, 300.0, splits[:-1]))
        splits[4]["time_seconds"] = splits[3]["time_seconds"]
        self.assertIsNone(validated_segments("Y", 500, 300.0, splits))


    def test_1650_midpoint_is_interpolated(self) -> None:
        sections = (30.0,) * 16 + (40.0,) + (30.0,) * 16
        self.assertAlmostEqual(half_ratio(sections), 1.0)


if __name__ == "__main__":
    unittest.main()
