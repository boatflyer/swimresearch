"""Small synthetic checks for cross-era identity and paired-event comparisons."""

import sys
import csv
import math
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swimresearch.analysis.analyze_illinois_longitudinal import annual_bests, matched_changes
from swimresearch.analysis.analyze_adjusted_improvement import adjusted_pairs, era
from swimresearch.analysis.analyze_stroke_trends import affinity_pairs, percent_gain, rank_improvements, summarize_persistence
from swimresearch.illinois_identity import IllinoisIdentityResolver


def swimmer(registration, birthday=date(2010, 4, 3)):
    return SimpleNamespace(
        usa_swimming_id=registration, first_name="Sample", last_name="Swimmer",
        date_of_birth=birthday, gender="F", team_code="TEST",
    )


class IllinoisLongitudinalTests(unittest.TestCase):
    def test_cross_era_registration_ids_merge_with_exact_profile(self):
        old, new = swimmer("OLD123"), swimmer("NEW987")
        resolver = IllinoisIdentityResolver([("early", 2018, old), ("late", 2026, new)])
        self.assertEqual(resolver.id_for_registration("OLD123"), resolver.id_for_registration("NEW987"))
        self.assertEqual(resolver.metrics["swimmers_spanning_2020_to_2025_gap"], 1)

    def test_same_year_registration_collision_does_not_merge(self):
        first, second = swimmer("ID1"), swimmer("ID2")
        resolver = IllinoisIdentityResolver([("one", 2018, first), ("two", 2018, second)])
        self.assertNotEqual(resolver.id_for_registration("ID1"), resolver.id_for_registration("ID2"))
        self.assertEqual(resolver.metrics["ambiguous_exact_profiles_not_linked"], 1)

    def test_annual_best_and_same_event_year_gap(self):
        common = {"swimmer_id": "synthetic", "gender": "F", "birth_year": "2010",
                  "course": "Y", "distance": 100, "stroke": "free", "source": "test"}
        rows = [
            {**common, "year": 2018, "age": 8, "time_seconds": 80},
            {**common, "year": 2018, "age": 8, "time_seconds": 78},
            {**common, "year": 2026, "age": 16, "time_seconds": 60},
            {**common, "year": 2026, "age": 16, "time_seconds": 59, "course": "L"},
        ]
        bests = annual_bests(rows)
        self.assertEqual(len(bests), 3)
        changes = matched_changes("synthetic", bests)
        self.assertEqual(len(changes), 1)
        self.assertAlmostEqual(changes[0]["percent_faster"], 100 * (78 - 60) / 78)

    def test_peer_relative_change_uses_same_age_and_period(self):
        self.assertEqual(era(2020), "early")
        self.assertIsNone(era(2022))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "changes.csv"
            fields = ["scope", "course", "distance", "first_age", "last_age",
                      "first_year", "last_year", "gender", "stroke",
                      "first_time_seconds", "last_time_seconds"]
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow(dict(zip(fields, ["enriched", "Y", "100", "10", "17", "2018", "2026", "F", "free", "80", "60"])))
            refs = {("F", "free", 10, "early"): 100, ("F", "free", 17, "late"): 70}
            raw, adjusted = adjusted_pairs(path, refs)[("F", "free")][0]
            self.assertAlmostEqual(raw, 25)
            self.assertAlmostEqual(adjusted, 100 * (1 - (60 / 70) / (80 / 100)))

    def test_ranked_improvement_uses_peer_ratios_and_year_gap(self):
        rows = [
            {"swimmer_id": "synthetic", "sex": "F", "stroke": "free", "age": 10,
             "year": 2018, "period": "early", "log_time": math.log(80)},
            {"swimmer_id": "synthetic", "sex": "F", "stroke": "free", "age": 17,
             "year": 2026, "period": "late", "log_time": math.log(60)},
        ]
        refs = {("F", "free", 10, "early"): (math.log(100), 0.1, 30),
                ("F", "free", 17, "late"): (math.log(70), 0.1, 30)}
        ranked, summary = rank_improvements(rows, refs)
        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0]["rank_within_sex_stroke"], 1)
        self.assertAlmostEqual(ranked[0]["peer_relative_percent_faster"],
                               round(100 * (1 - (60 / 70) / (80 / 100)), 3))
        self.assertEqual(summary[0]["multi_season_both_ends"], 0)
        self.assertGreater(percent_gain(math.log(1.1), math.log(0.9)), 0)

    def test_affinity_requires_same_year_strokes_at_both_ends(self):
        rows = []
        for year, period, free, back in ((2018, "early", 70, 80), (2026, "late", 60, 55)):
            for stroke, seconds in (("free", free), ("back", back)):
                rows.append({"swimmer_id": "synthetic", "sex": "F", "stroke": stroke,
                             "age": 10 if period == "early" else 18, "year": year,
                             "period": period, "log_time": math.log(seconds)})
        refs = {(sex, stroke, age, period): (math.log(70), 0.1, 30)
                for sex, stroke, age, period in (("F", "free", 10, "early"), ("F", "back", 10, "early"),
                                                  ("F", "free", 18, "late"), ("F", "back", 18, "late"))}
        pairs = affinity_pairs(rows, refs)
        self.assertEqual(len(pairs), 1)
        self.assertGreater(pairs[0]["early_advantage_sd"], 0)
        self.assertLess(pairs[0]["late_advantage_sd"], 0)
        rows[-1]["year"] = 2025
        self.assertEqual(affinity_pairs(rows, refs), [])

    def test_small_affinity_groups_do_not_get_a_correlation(self):
        pairs = [{"sex": "F", "stroke_a": "free", "stroke_b": "back",
                  "early_advantage_sd": float(i), "late_advantage_sd": float(i)} for i in range(9)]
        self.assertEqual(summarize_persistence(pairs, bootstrap_reps=10)[0]["spearman_rho"], "")
        pairs.append({"sex": "F", "stroke_a": "free", "stroke_b": "back",
                      "early_advantage_sd": 9.0, "late_advantage_sd": 9.0})
        self.assertEqual(summarize_persistence(pairs, bootstrap_reps=10)[0]["spearman_rho"], 1.0)


if __name__ == "__main__":
    unittest.main()
