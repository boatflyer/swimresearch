"""Statistical checks for the direct free/back adjustment."""
import unittest
from collections import defaultdict

import numpy as np

from swimresearch.analysis.analyze_free_back_skill import matched_cells, measures, residual_association


class FreeBackSkillTests(unittest.TestCase):
    def test_shared_measured_skill_is_removed_and_extra_association_survives(self):
        rng = np.random.default_rng(8421)
        n, cells = 3600, 60
        skill = rng.normal(size=n)*4
        ex, ey = rng.normal(size=(2, n))
        people = [f'p{i % 60}' for i in range(n)]
        meets = [f'm{i // 60}' for i in range(n)]
        def center(v):
            a = v.reshape(cells, -1)
            return (a-a.mean(axis=1, keepdims=True)).ravel()
        z = center(skill)[:, None]
        x = center(skill+ex)
        null = residual_association(x, center(skill+ey), z, people, meets, cells)
        self.assertGreater(null['unadjusted_same_sample_r'], .9)
        self.assertLess(abs(null['adjusted_r']), .04)
        linked = residual_association(x, center(skill+.7*ex+ey), z, people, meets, cells)
        self.assertGreater(linked['adjusted_r'], .5)
        self.assertLess(linked['adjusted_r'], .65)

    def test_matches_full_peer_dummy_regression_and_two_way_covariance(self):
        rng = np.random.default_rng(923)
        cells = []
        for meet in range(12):
            skill = rng.normal(size=16)
            free, back = skill+rng.normal(size=16), skill+rng.normal(size=16)
            breast, fly = skill+rng.normal(size=16), skill+rng.normal(size=16)
            cells.append([dict(x=np.exp(free[i]+4), y=np.exp(back[i]+4),
                               breast=np.exp(breast[i]+4), fly=np.exp(fly[i]+4),
                               swimmer=f'p{i}', meet=f'm{meet}') for i in range(16)])
        for metric in ('rank', 'log_time'):
            with self.subTest(metric=metric):
                x, y, z = measures(cells, ('breast', 'fly'), metric)
                people = [r['swimmer'] for c in cells for r in c]
                meets = [r['meet'] for c in cells for r in c]
                dummy = np.eye(12)[np.repeat(np.arange(12), 16)]
                design = np.column_stack([x, z, dummy])
                inverse = np.linalg.inv(design.T@design)
                coefficient = inverse@design.T@y
                residual = y-design@coefficient
                def meat(labels):
                    buckets = defaultdict(lambda: np.zeros(design.shape[1]))
                    for row, error, label in zip(design, residual, labels):
                        buckets[label] += row*error
                    n, k = design.shape
                    g = len(buckets)
                    return g/(g-1)*(n-1)/(n-k)*sum(np.outer(v, v) for v in buckets.values())
                covariance = inverse@(meat(people)+meat(meets)-meat(list(zip(people, meets))))@inverse
                actual = residual_association(x, y, z, people, meets, len(cells))
                xr = x-z@np.linalg.lstsq(z, x, rcond=None)[0]
                yr = y-z@np.linalg.lstsq(z, y, rcond=None)[0]
                scale = np.sqrt((xr@xr)/(yr@yr))
                self.assertAlmostEqual(actual['conditional_slope'], coefficient[0], 12)
                self.assertAlmostEqual(actual['adjusted_r'], coefficient[0]*scale, 12)
                self.assertAlmostEqual(actual['cluster_se'], np.sqrt(covariance[0, 0])*scale, 12)

    def test_proxy_excludes_targets_and_requires_complete_matched_age(self):
        rows = []
        for person in range(10):
            for stroke in ('free', 'back', 'breast', 'fly'):
                if person == 8 and stroke == 'fly':
                    continue
                rows.append(dict(swimmer=str(person), meet='meet', sex='F', course='Y',
                                 age=13 if person == 9 and stroke == 'back' else 12,
                                 stable=True, stroke=stroke, time=40+person+len(stroke)))
        cells = matched_cells(rows, 'Y', 'F', ('breast', 'fly'))
        self.assertEqual(len(cells), 1)
        self.assertEqual(len(cells[0]), 8)
        _, _, z1 = measures(cells, ('breast', 'fly'), average=True)
        changed = [[{**r, 'x': 10_000-r['x'], 'y': 500*r['y']} for r in c] for c in cells]
        _, _, z2 = measures(changed, ('breast', 'fly'), average=True)
        np.testing.assert_array_equal(z1, z2)
        self.assertEqual(matched_cells(rows, 'Y', 'M', ('breast', 'fly')), [])
        self.assertEqual(matched_cells(rows, 'Y', 'F', ('breast', 'fly'), minimum=9), [])


if __name__ == '__main__':
    unittest.main()
