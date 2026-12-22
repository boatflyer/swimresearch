"""Validate clustered inference against an explicit fixed-effect regression."""
import unittest
import csv
import tempfile
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

from swimresearch.analysis.analyze_expanded_significance import association, holm_adjust, stroke_cells, load_selected


class ExpandedSignificanceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20260930)
        self.cells = []
        for meet in range(12):
            for age in range(2):
                cell = []
                for person in range(14):
                    x = rng.normal()
                    cell.append({"x": x, "y": .35 * x + rng.normal(),
                                 "swimmer": f"{age}:{person}", "meet": meet,
                                 "year": 2021 + meet % 6})
                self.cells.append(cell)

    def test_two_way_covariance_matches_full_design(self):
        result = association(self.cells)
        n = sum(map(len, self.cells))
        design = np.zeros((n, len(self.cells) + 1))
        y = np.zeros(n)
        people, meets, offset = [], [], 0
        for index, cell in enumerate(self.cells):
            count = len(cell)
            span = slice(offset, offset + count)
            design[span, index] = 1
            design[span, -1] = (rankdata([r["x"] for r in cell]) - (count + 1) / 2) / count
            y[span] = (rankdata([r["y"] for r in cell]) - (count + 1) / 2) / count
            people.extend(r["swimmer"] for r in cell)
            meets.extend(r["meet"] for r in cell)
            offset += count
        bread = np.linalg.inv(design.T @ design)
        beta = bread @ design.T @ y
        residual = y - design @ beta

        def covariance(labels):
            groups = defaultdict(list)
            for index, label in enumerate(labels):
                groups[label].append(index)
            meat = np.zeros_like(bread)
            for indices in groups.values():
                score = design[indices].T @ residual[indices]
                meat += np.outer(score, score)
            count = len(groups)
            return bread @ meat @ bread * count / (count - 1) * (n - 1) / (n - design.shape[1])

        v = covariance(people) + covariance(meets) - covariance(list(zip(people, meets)))
        scale = np.sqrt(np.sum(design[:, -1] ** 2) / np.sum(y ** 2))
        self.assertAlmostEqual(result["rank_r"], beta[-1] * scale)
        self.assertAlmostEqual(result["cluster_se"], np.sqrt(v[-1, -1]) * scale)
        self.assertEqual(result["df"], 11)

    def test_sign_symmetry_and_holm(self):
        positive = association(self.cells)
        negative = association([[{**r, "y": -r["y"]} for r in cell] for cell in self.cells])
        self.assertAlmostEqual(positive["rank_r"], -negative["rank_r"])
        self.assertAlmostEqual(positive["p_two_sided"], negative["p_two_sided"])
        np.testing.assert_allclose(holm_adjust([.01, .04, .03]), [.03, .06, .06])

    def test_stroke_matching_rejects_local_and_changed_ages(self):
        rows = []
        for swimmer, age, stable in (("ok", 12, True), ("birthday", 12, True), ("local", 12, False)):
            for stroke in ("free", "back"):
                rows.append({"meet": "m", "swimmer": swimmer, "age": age + (swimmer == "birthday" and stroke == "back"),
                             "sex": "F", "course": "Y", "stroke": stroke, "stable": stable, "time": 60})
        primary = stroke_cells(rows, "Y", "F", "free", "back", True, 1)
        self.assertEqual([r["swimmer"] for cell in primary for r in cell], ["ok"])
        broad = stroke_cells(rows, "Y", "F", "free", "back", False, 1)
        self.assertEqual({r["swimmer"] for cell in broad for r in cell}, {"ok", "local"})

    def test_100_selection_does_not_require_split_fields(self):
        # No split columns at all: a paired 100 observation remains usable.
        base={"course":"Y","distance":"100","gender":"F","status":"valid",
              "age":"14","swimmer_id":"linked:a","meet_id":"meet:a",
              "meet_start_date":"2026-09-27","identity_quality":"exact_name_dob_sex"}
        rows=[dict(base,stroke="free",time_seconds="60"),dict(base,stroke="back",time_seconds="70")]
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"times.csv"
            with path.open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            hundreds,twohundreds,_,_=load_selected(path)
        self.assertEqual(len(hundreds),2)
        self.assertEqual(twohundreds,[])
        self.assertEqual(len(stroke_cells(hundreds,"Y","F","free","back",True,1)[0]),1)


if __name__ == "__main__":
    unittest.main()
