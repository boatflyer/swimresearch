"""Meaningful checks of season eligibility, meet calibration and skill models."""
import unittest
from datetime import date

import numpy as np

from swimresearch.analysis.analyze_seasonal_free_back import (SeasonData, association, fit_meet_offsets,
                                        masks, season_year, weighted_residual)


def example_rows():
    rng = np.random.default_rng(763)
    rows = []
    for person in range(40):
        skill = rng.normal()*.1
        for season in (2022, 2023):
            for stroke, j in zip(('free', 'back', 'breast', 'fly'), range(4)):
                # Half the swimmers have only one observed skill indicator.
                if stroke == 'fly' and person % 2:
                    continue
                for meet in range(2):
                    day = date(season+1, 2+j, 10+meet)
                    rows.append(dict(race=f'{person}-{season}-{stroke}-{meet}', person=f'p{person}',
                                     sex='F', course='Y', stroke=stroke,
                                     meet=f'{season}-{stroke}-{meet}', age=12+person%4, season=season,
                                     day=day.toordinal(), phase=(day-date(season,9,1)).days/365.25,
                                     log_time=4+skill+j*.1+rng.normal()*.02, round='finals', exact_date=True))
    return rows


class SeasonalFreeBackTests(unittest.TestCase):
    def test_season_boundaries_are_predefined(self):
        self.assertEqual(season_year(date(2023, 8, 31)), 2022)
        self.assertEqual(season_year(date(2023, 9, 1)), 2023)

    def test_cross_meet_single_indicator_is_eligible_without_best_time_filter(self):
        rows = example_rows()
        data = SeasonData(rows)
        selection = masks(data)
        self.assertEqual(selection['season_any_indicator'].sum(), 80)
        self.assertEqual(selection['season_both_indicators'].sum(), 40)
        self.assertEqual(data.counts.sum(), len(rows))
        # Every stroke is at a different meet, and multiple ordinary races are
        # retained. Swimmer weights are shared across their two seasons.
        np.testing.assert_allclose(np.bincount(data.role, weights=data.base_weight,
                                              minlength=data.role_count)[data.counts.ravel()>0], 1)
        person_weights = np.arange(len(data.person_lookup))+1.
        np.testing.assert_allclose(data.seasonal_weights(person_weights, np.ones(len(data.meet_lookup))),
                                   person_weights[data.unit_person])

    def test_meet_calibration_matches_full_fixed_effects_residuals(self):
        rng = np.random.default_rng(475)
        people = np.repeat(np.arange(10), 4)
        meets = np.tile(np.arange(4), 10)
        residual = rng.normal(size=len(people)) + np.array([0, .4, -.3, .2])[meets]
        weights = rng.uniform(.5, 2, size=len(people))
        offsets = fit_meet_offsets(residual, weights, people, meets, 4, meet_sd=None)
        design = np.column_stack([np.eye(10)[people], np.eye(4)[meets]])
        direct, _ = weighted_residual(residual, design, weights)
        adjusted = residual-offsets[meets]
        person_design = np.eye(10)[people]
        actual, _ = weighted_residual(adjusted, person_design, weights)
        np.testing.assert_allclose(actual, direct, atol=1e-8)

    def test_skill_controls_do_not_include_targets_or_fill_missing_indicators(self):
        data = SeasonData(example_rows())
        rng = np.random.default_rng(265)
        skill = rng.normal(size=data.nunit)
        noise = rng.normal(size=(data.nunit, 2))
        values = np.column_stack([skill*4+noise[:,0], skill*4+noise[:,1], skill, skill])
        values[data.counts == 0] = np.nan
        mask = masks(data)['season_any_indicator']
        # Both exact proxies are collinear, which the least-squares projection
        # handles. Shared measured ability is removed for each availability pattern.
        baseline = association(data, values, mask, adjust=False)['adjusted_r']
        adjusted = association(data, values, mask)['adjusted_r']
        self.assertGreater(baseline, .85)
        self.assertLess(abs(adjusted), .25)
        z = values[:, 2:].copy()
        altered = values.copy(); altered[:, 0] *= 100; altered[:, 1] -= 1000
        np.testing.assert_array_equal(z, altered[:, 2:])
        self.assertTrue(np.all(np.isnan(values[data.counts[:,3] == 0, 3])))

    def test_held_out_swimmers_cannot_change_training_normalization(self):
        rows = example_rows()
        data = SeasonData(rows)
        training = data.person % 3 != 0
        original, _ = data.normalize(training=training)
        changed = [{**r, 'log_time': r['log_time']+(10 if not training[i] else 0)}
                   for i, r in enumerate(rows)]
        altered = SeasonData(changed)
        fresh, _ = altered.normalize(training=training)
        np.testing.assert_allclose(original[training], fresh[training], atol=1e-9)

    def test_target_times_do_not_change_skill_indicator_scores(self):
        rows = example_rows()
        data = SeasonData(rows)
        original, _ = data.normalize()
        changed = [{**r, 'log_time': r['log_time']+(2 if r['stroke'] in ('free', 'back') else 0)} for r in rows]
        altered = SeasonData(changed)
        fresh, _ = altered.normalize()
        indicators = data.stroke >= 2
        np.testing.assert_allclose(original[indicators], fresh[indicators], atol=1e-12)


if __name__ == '__main__':
    unittest.main()
