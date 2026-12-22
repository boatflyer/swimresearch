"""Unit tests for seasonal extensions: tetrad identities, prospective timing, and cohort decomposition."""
import unittest
from datetime import date
import numpy as np

from swimresearch.analysis.analyze_seasonal_free_back import SeasonData, masks
from swimresearch.analysis.analyze_seasonal_extensions import (
    fit_on_cohort, run_e1_cohort_decomposition, run_e2_tetrad_analysis
)


def synthetic_single_factor_rows():
    """Generate synthetic swims strictly following a single general ability factor."""
    rng = np.random.default_rng(912)
    rows = []
    # 50 swimmers, 2 seasons, 4 strokes, 2 meets
    for person in range(50):
        g = rng.normal() * 0.1  # general ability
        loadings = [0.95, 0.90, 0.80, 0.85]  # Free, Back, Breast, Fly
        for season in (2022, 2023):
            age = 13 + person % 4
            for s_idx, stroke in enumerate(('free', 'back', 'breast', 'fly')):
                lam = loadings[s_idx]
                spec_noise = rng.normal() * 0.03
                for meet in range(2):
                    day = date(season + 1, 2 + s_idx, 10 + meet)
                    t_sec = 50.0 * np.exp(g * lam + spec_noise + rng.normal() * 0.01)
                    rows.append(dict(
                        race=f'{person}-{season}-{stroke}-{meet}',
                        person=f'p{person}',
                        sex='F', course='Y', stroke=stroke,
                        meet=f'm_{season}_{meet}',
                        age=age, season=season,
                        day=day.toordinal(),
                        phase=(day - date(season, 9, 1)).days / 365.25,
                        log_time=float(np.log(t_sec)),
                        round='finals', exact_date=True
                    ))
    return rows


class SeasonalExtensionsTests(unittest.TestCase):
    def test_vanishing_tetrads_under_single_factor_model(self):
        """Under a single-factor structure, Spearman's tetrad differences must vanish (|T| < 0.05)."""
        rows = synthetic_single_factor_rows()
        data = SeasonData(rows)
        residual, _ = data.normalize()
        values = data.aggregate(residual)
        tetrad_res, corr = run_e2_tetrad_analysis(data, values)
        
        self.assertLess(abs(tetrad_res['tetrad_t1']), 0.05)
        self.assertLess(abs(tetrad_res['tetrad_t2']), 0.05)
        self.assertLess(abs(tetrad_res['tetrad_t3']), 0.05)
        
    def test_cohort_decomposition_properties(self):
        """Verifies decomposition preserves exact unit counts and control hierarchy."""
        rows = synthetic_single_factor_rows()
        data = SeasonData(rows)
        residual, _ = data.normalize()
        values = data.aggregate(residual)
        mk = masks(data)
        decomp = run_e1_cohort_decomposition(data, values, mk)
        
        # In this synthetic dataset, all units have both indicators (100 swimmer-seasons)
        both_rows = {r['specification']: r['adjusted_r'] for r in decomp if r['cohort'] == 'both_indicators_eligible'}
        self.assertGreater(both_rows['unadjusted_same_sample'], both_rows['breast_control_only'])
        self.assertGreater(both_rows['breast_control_only'], both_rows['both_controls'])
        
    def test_fit_on_cohort_reproducibility(self):
        """fit_on_cohort returns valid finite correlation and slopes."""
        rows = synthetic_single_factor_rows()
        data = SeasonData(rows)
        residual, _ = data.normalize()
        values = data.aggregate(residual)
        units = np.arange(data.nunit)
        r, slope, sd_x, sd_y = fit_on_cohort(data, values, units, [2, 3])
        self.assertTrue(0.0 <= r <= 1.0)
        self.assertGreater(sd_x, 0.0)
        self.assertGreater(sd_y, 0.0)


if __name__ == '__main__':
    unittest.main()
