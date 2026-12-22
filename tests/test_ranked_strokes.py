import json
import tempfile
import unittest
from pathlib import Path

import swimresearch.analysis.analyze_ranked_strokes as study


class RankedStrokeTests(unittest.TestCase):
    def test_statistics_and_ties(self):
        self.assertEqual(study.average_ranks([4, 1, 1, 3]), [4, 1.5, 1.5, 3])
        self.assertAlmostEqual(study.correlation([1, 2, 3], [6, 4, 2]), -1)
        self.assertIsNone(study.correlation([1, 1, 1], [2, 3, 4]))
        self.assertIsNone(study.correlation([1, 2], [2, 3]))

    def test_analysis_scope_join_missingness_ties_and_best_times(self):
        with tempfile.TemporaryDirectory(dir=study.ROOT) as directory:
            root = Path(directory)
            ranks = []
            times = []
            for gender in ("M", "F"):
                for stroke in study.STROKES.values():
                    for swimmer_id, rank in ((1, 1), (2, 2), (3, 3), (4, 3)):
                        sid = swimmer_id + (10 if gender == "F" else 0)
                        ranks.append(dict(zip(study.RANK_FIELDS, [sid, str(sid), gender, stroke, rank, "L", 100, "29", "test", "test://rankings"])))
                        if stroke == "fly" and swimmer_id == 4:
                            continue
                        value = 50 + swimmer_id if stroke != "breast" else 70 - swimmer_id
                        times.append(dict(zip(study.TIME_FIELDS, [sid, gender, stroke, "L", 100, "29", value, str(value), "", "test://times"])))
            times.extend([{**times[0], "time_seconds": 99}, {**times[0], "season_id": "28", "time_seconds": 1}, {**times[0], "course": "Y", "time_seconds": 2}, {**times[0], "distance": 200, "time_seconds": 3}])
            study.write_csv(root / "rankings.csv", study.RANK_FIELDS, ranks)
            study.write_csv(root / "times.csv", study.TIME_FIELDS, times)
            argv = ["--rankings", str(root / "rankings.csv"), "--times", str(root / "times.csv"), "--top", "3", "--output", str(root / "output")]
            self.assertEqual(study.main(argv), 0)
            output = study.read_csv(root / "output/correlations.csv")
            self.assertEqual(len(output), 2 * 4 * 2 * 6)
            pair = next(r for r in output if r["gender"] == "M" and r["anchor_stroke"] == "free" and r["missing_policy"] == "pairwise" and r["stroke_a"] == "free" and r["stroke_b"] == "breast")
            self.assertEqual(pair["cohort_n"], "4")
            self.assertEqual(pair["paired_n"], "4")
            self.assertAlmostEqual(float(pair["pearson_r"]), -1)
            complete = [r for r in output if r["missing_policy"] == "complete"]
            self.assertTrue(all(r["paired_n"] == "3" for r in complete))
            manifest = json.loads((root / "output/manifest.json").read_text())
            self.assertEqual(manifest["scope"]["season_id"], "29")
            self.assertEqual(len(manifest["inputs"][0]["sha256"]), 64)
            ranks[0]["course"] = "Y"
            study.write_csv(root / "rankings.csv", study.RANK_FIELDS, ranks)
            with self.assertRaisesRegex(ValueError, "single course"):
                study.load_rankings([str(root / "rankings.csv")])
