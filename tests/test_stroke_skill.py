"""Check general pair selection and accumulated-family deduplication."""
import unittest

import numpy as np

from swimresearch.analysis.analyze_free_back_skill import matched_cells, measures
from swimresearch.analysis.analyze_stroke_skill import PAIRS, STROKES, STRATA, combine_family, models


class StrokeSkillTests(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for meet in range(3):
            for person in range(12):
                for i, stroke in enumerate(STROKES):
                    if person == 10 and stroke == 'fly':
                        continue
                    self.rows.append(dict(
                        swimmer=f'p{person}', meet=f'm{meet}', sex='F', course='Y', stable=True,
                        age=13 if person == 11 and stroke == 'breast' else 12,
                        stroke=stroke, time=50+10*i+person*(i+1)+meet,
                    ))

    def test_all_six_pairs_have_correct_targets_controls_and_same_joint_sample(self):
        common = None
        for pair in PAIRS:
            with self.subTest(pair=pair):
                specifications = models(pair)
                self.assertEqual(len(specifications), 5)
                for _, controls, _, _ in specifications:
                    self.assertFalse(set(pair) & set(controls))
                controls = specifications[0][1]
                self.assertEqual(set(pair) | set(controls), set(STROKES))
                cells = matched_cells(self.rows, 'Y', 'F', controls, pair=pair)
                members = {(r['meet'], r['swimmer'], r['age']) for c in cells for r in c}
                self.assertEqual(len(members), 30)
                if common is not None:
                    self.assertEqual(members, common)
                common = members
                source = {(r['meet'], r['swimmer'], r['stroke']): r['time'] for r in self.rows}
                for cell in cells:
                    for r in cell:
                        self.assertEqual(r['x'], source[r['meet'], r['swimmer'], pair[0]])
                        self.assertEqual(r['y'], source[r['meet'], r['swimmer'], pair[1]])
                for metric in ('rank', 'log_time'):
                    _, _, controls_before = measures(cells, controls, metric)
                    changed = [[{**r, 'x': r['x']*100, 'y': 5000-r['y']} for r in c] for c in cells]
                    _, _, controls_after = measures(changed, controls, metric)
                    np.testing.assert_array_equal(controls_before, controls_after)

    def test_rejects_target_in_control(self):
        with self.assertRaisesRegex(ValueError, 'excluded'):
            matched_cells(self.rows, 'Y', 'F', ('back',), pair=('free', 'back'))
        with self.assertRaisesRegex(ValueError, 'distinct'):
            matched_cells(self.rows, 'Y', 'F', ('breast',), pair=('free', 'free'))

    def test_exact_historical_partial_test_is_counted_once_and_holm_is_correct(self):
        results = []
        for course, sex in STRATA:
            for pair in PAIRS:
                for model, controls, _, metric in models(pair):
                    results.append(dict(analysis='other_stroke_adjusted', course=course, sex=sex,
                                        stroke_a=pair[0], stroke_b=pair[1], model=model,
                                        controls='+'.join(controls), metric=metric,
                                        p_two_sided=.0001*(len(results)+1)))
        duplicate = next(r for r in results if (r['course'], r['sex'], r['stroke_a'], r['stroke_b'],
                                                r['model'], r['controls'], r['metric']) ==
                         ('Y', 'F', 'back', 'breast', 'single', 'free', 'rank'))
        historical = [{**duplicate, 'analysis': 'freestyle_adjusted'},
                      dict(analysis='100_stroke', course='Y', sex='F', stroke_a='free',
                           stroke_b='back', p_two_sided=.05)]
        combined, reused = combine_family(historical, results)
        self.assertEqual(reused, 1)
        self.assertEqual(len(combined), 121)
        self.assertEqual(len(results), 120)
        maximum = 0
        for i, row in enumerate(sorted(combined, key=lambda r: float(r['p_two_sided']))):
            maximum = max(maximum, (len(combined)-i)*float(row['p_two_sided']))
            self.assertAlmostEqual(row['holm_p_all_tests'], min(1, maximum), 14)
        self.assertTrue(all('holm_p_all_tests' in r for r in results))
        with self.assertRaisesRegex(ValueError, 'Duplicate new'):
            combine_family([], results+[results[0]])


if __name__ == '__main__':
    unittest.main()
