"""Seasonal free/back association with non-circular, optionally observed skill proxies.

Keep all valid races, normalize recorded age/calendar/round, calibrate meet
offsets using repeat swimmer-seasons, then average meets within swimmer-season.
The primary adjusted cohort needs free, back and at least one other stroke.
No missing indicator is inferred from either target. Export aggregates only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from scipy import linalg, sparse

from swimresearch.research_storage import digest, iter_rows

STROKES = ('free', 'back', 'breast', 'fly')
STRATA = (('Y', 'F'), ('Y', 'M'), ('L', 'F'), ('L', 'M'))
FIRST_SEASON, LAST_SEASON = 2021, 2025
RULES = ('season_any_indicator', 'all_pairs_unadjusted', 'season_both_indicators',
         'season_close_dates_30d', 'season_repeated_meets', 'season_bests',
         'season_no_meet_correction', 'season_unpooled_meet_correction',
         'breast_only_pattern', 'fly_only_pattern')


def season_year(day):
    return day.year - (day.month < 9)


def select_races(source, season_window=True):
    selected, audit, seen = [], Counter(), set()
    for row in iter_rows(source):
        audit['source_rows'] += 1
        if (row['distance'] != '100' or row['stroke'] not in STROKES
                or row['course'] not in ('Y', 'L') or row['gender'] not in ('F', 'M')
                or row['status'] != 'valid'):
            continue
        audit['valid_100_candidates'] += 1
        if not row['age'] or not 8 <= int(row['age']) <= 19:
            audit['missing_or_outside_age'] += 1
            continue
        if row['identity_quality'] == 'meet_local' or not row['swimmer_id'] or not row['meet_id']:
            audit['unlinked_identity'] += 1
            continue
        seconds = float(row['time_seconds'])
        if not math.isfinite(seconds) or seconds <= 0:
            audit['invalid_time'] += 1
            continue
        if row['date']:
            day = date.fromisoformat(row['date'][:10])
            exact = True
        else:
            start = date.fromisoformat(row['meet_start_date'][:10])
            end = date.fromisoformat((row['meet_end_date'] or row['meet_start_date'])[:10])
            if season_year(start) != season_year(end):
                audit['ambiguous_season_boundary'] += 1
                continue
            day = start + (end-start)//2
            exact = False
        season = season_year(day)
        if season_window and not FIRST_SEASON <= season <= LAST_SEASON:
            audit['outside_complete_season_window'] += 1
            continue
        race_id = row['race_id']
        if race_id in seen:
            audit['duplicate_race_id'] += 1
            continue
        seen.add(race_id)
        selected.append(dict(race=race_id, person=row['swimmer_id'], sex=row['gender'],
                             course=row['course'], stroke=row['stroke'], meet=row['meet_id'],
                             age=int(row['age']), season=season, day=day.toordinal(),
                             phase=(day-date(season, 9, 1)).days/365.25,
                             log_time=math.log(seconds), round=row['round'], exact_date=exact))
    audit['selected_races'] = len(selected)
    return selected, dict(audit)


def nuisance_design(rows):
    # Smooth age curves by season pool thin single-year cells; actual recorded
    # age is used separately for every race, including birthdays within season.
    age = np.array([(r['age']-13.5)/5.5 for r in rows])
    basis = np.column_stack([np.ones(len(rows)), age, age**2, age**3]
                            + [np.maximum(age-(k-13.5)/5.5, 0)**3 for k in (11, 14, 17)])
    phase = np.array([r['phase']-.5 for r in rows])
    season = np.array([r['season'] for r in rows])
    columns = []
    for year in range(FIRST_SEASON, LAST_SEASON+1):
        indicator = (season == year).astype(float)
        columns.extend((basis*indicator[:, None]).T)
        columns.extend([phase*indicator, phase**2*indicator])
    columns.extend([age*phase, np.array([r['round'] == 'prelim' for r in rows], float),
                    np.array([r['round'] == 'swim_off' for r in rows], float)])
    return np.column_stack(columns)


def codes(labels):
    lookup = {}
    result = []
    for label in labels:
        if label not in lookup:
            lookup[label] = len(lookup)
        result.append(lookup[label])
    return np.array(result, int), lookup


def divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)


def fit_meet_offsets(residual, weights, people, meets, meet_count, meet_sd=.05):
    """Weighted FWL for swimmer-season and meet fixed effects.

    Schur complement removes person-season intercepts. Thus a faster field
    alone cannot be estimated as a faster meet. Singleton person-seasons add
    no meet-calibration information. A 0.05-log-unit working prior shrinks weak
    calibration links; an unpooled sensitivity disables this penalty. The tiny
    numerical ridge chooses an origin in disconnected components.
    """
    person_count = int(people.max())+1
    person_weight = np.bincount(people, weights=weights, minlength=person_count)
    cross = sparse.coo_matrix((weights, (people, meets)), shape=(person_count, meet_count)).tocsr()
    scaled = cross.multiply(divide(np.ones(person_count), person_weight)[:, None])
    normal = np.diag(np.bincount(meets, weights=weights, minlength=meet_count)) - (cross.T@scaled).toarray()
    person_mean = divide(np.bincount(people, weights=weights*residual, minlength=person_count), person_weight)
    rhs = np.bincount(meets, weights=weights*residual, minlength=meet_count) - cross.T@person_mean
    within_variance = float(np.sum(weights*(residual-person_mean[people])**2)/max(weights.sum(), 1e-12))
    penalty = within_variance/(meet_sd**2) if meet_sd is not None else 0.
    stabilizer = max(float(np.trace(normal)/max(meet_count, 1)), 1)*1e-9
    normal.flat[::meet_count+1] += stabilizer+penalty
    return linalg.solve(normal, rhs, assume_a='pos', check_finite=False)


class SeasonData:
    def __init__(self, rows):
        self.rows = rows
        self.n = len(rows)
        self.person, self.person_lookup = codes([r['person'] for r in rows])
        self.meet, self.meet_lookup = codes([r['meet'] for r in rows])
        self.unit, unit_lookup = codes([(r['person'], r['season']) for r in rows])
        self.unit_keys = list(unit_lookup)
        self.unit_person = np.array([self.person_lookup[p] for p, _ in self.unit_keys])
        self.season = np.array([s for _, s in self.unit_keys])
        self.nunit = len(self.unit_keys)
        self.stroke = np.array([STROKES.index(r['stroke']) for r in rows])
        self.log_time = np.array([r['log_time'] for r in rows])
        self.phase = np.array([r['phase'] for r in rows])
        self.role = self.unit*4 + self.stroke
        self.role_count = self.nunit*4
        self.counts = np.bincount(self.role, minlength=self.role_count).reshape(-1, 4)
        self.anchor_age = np.zeros(self.nunit)
        self.dates = np.full((self.nunit, 4), np.nan)
        self.meet_counts = np.zeros((self.nunit, 4), int)
        self.role_rows = defaultdict(list)
        for i, row in enumerate(rows):
            self.role_rows[self.role[i]].append(i)
        self.base_weight = np.zeros(self.n)
        self.best_indices = []
        self.half = np.zeros(self.n, int)
        rng = np.random.default_rng(718)
        for role, indices in self.role_rows.items():
            unit, stroke = divmod(role, 4)
            self.dates[unit, stroke] = np.median(self.phase[indices])
            by_meet = defaultdict(list)
            for i in indices:
                by_meet[self.meet[i]].append(i)
            self.meet_counts[unit, stroke] = len(by_meet)
            ordering = np.array(sorted(by_meet))
            rng.shuffle(ordering)
            for j, meet in enumerate(ordering):
                ii = by_meet[meet]
                self.base_weight[ii] = 1/(len(by_meet)*len(ii))
                self.half[ii] = j % 2
            self.best_indices.append(min(indices, key=lambda i: (self.log_time[i], rows[i]['race'])))
        first = {}
        for i, row in enumerate(rows):
            if self.unit[i] not in first or row['day'] < rows[first[self.unit[i]]]['day']:
                first[self.unit[i]] = i
        self.anchor_age = np.array([rows[first[u]]['age'] for u in range(self.nunit)])
        self.role_dates = self.dates.copy()
        # A seasonal observation belongs to multiple meets. These memberships
        # carry the meet multiplier into the seasonal population weighting.
        memberships = sorted(set(zip(self.unit, self.meet)))
        self.member_unit = np.array([u for u, _ in memberships])
        self.member_meet = np.array([m for _, m in memberships])
        self.member_count = np.bincount(self.member_unit, minlength=self.nunit)
        self.blocks = []
        for stroke in range(4):
            ii = np.flatnonzero(self.stroke == stroke)
            self.blocks.append((ii, nuisance_design([rows[i] for i in ii])))

    def seasonal_weights(self, person_weights, meet_weights):
        return (person_weights[self.unit_person]
                * divide(np.bincount(self.member_unit, weights=meet_weights[self.member_meet],
                                     minlength=self.nunit), self.member_count))

    def normalize(self, multiplier=None, training=None, correct_meets=True, meet_sd=.05):
        multiplier = np.ones(self.n) if multiplier is None else multiplier
        train = np.ones(self.n) if training is None else training.astype(float)
        residual, diagnostics = np.zeros(self.n), []
        for stroke, (ii, design) in enumerate(self.blocks):
            w = self.base_weight[ii]*multiplier[ii]*train[ii]
            normal = design.T@(w[:, None]*design)
            ridge = max(float(np.trace(normal)/len(normal)), 1)*1e-9
            coefficient = linalg.solve(normal+np.eye(len(normal))*ridge,
                                       design.T@(w*self.log_time[ii]), assume_a='pos', check_finite=False)
            z = self.log_time[ii]-design@coefficient
            meet_offsets = fit_meet_offsets(z, w, self.unit[ii], self.meet[ii], len(self.meet_lookup), meet_sd)
            residual[ii] = z-meet_offsets[self.meet[ii]] if correct_meets else z
            repeated = self.meet_counts[self.unit[ii], stroke] >= 2
            calibrated = set(self.meet[ii][repeated & (train[ii] > 0)])
            diagnostics.append(dict(stroke=STROKES[stroke], reference_races=len(ii),
                                    reference_swimmer_seasons=int(np.sum(self.counts[:, stroke] > 0)),
                                    meets=int(len(set(self.meet[ii]))), repeat_linked_meets=len(calibrated),
                                    meet_offset_rms_log=float(np.sqrt(np.mean(meet_offsets**2))),
                                    meet_offset_max_abs_log=float(np.max(np.abs(meet_offsets)))))
        return residual, diagnostics

    def aggregate(self, residual, multiplier=None, best=False):
        multiplier = np.ones(self.n) if multiplier is None else multiplier
        w = self.base_weight*multiplier
        if best:
            w = np.zeros(self.n)
            w[self.best_indices] = multiplier[self.best_indices]
        denominator = np.bincount(self.role, weights=w, minlength=self.role_count)
        values = divide(np.bincount(self.role, weights=w*residual, minlength=self.role_count), denominator)
        values[denominator == 0] = np.nan
        return values.reshape(-1, 4)


def masks(data):
    paired = np.all(data.counts[:, :2] > 0, axis=1)
    breast, fly = data.counts[:, 2] > 0, data.counts[:, 3] > 0
    any_indicator = paired & (breast | fly)
    date_span = np.nanmax(data.dates, axis=1)-np.nanmin(data.dates, axis=1)
    repeated = np.all((data.meet_counts >= 2) | (data.counts == 0), axis=1)
    return dict(season_any_indicator=any_indicator, all_pairs_unadjusted=paired,
                season_both_indicators=paired & breast & fly,
                season_close_dates_30d=any_indicator & (date_span <= 30/365.25),
                season_repeated_meets=any_indicator & repeated,
                season_bests=any_indicator, season_no_meet_correction=any_indicator,
                season_unpooled_meet_correction=any_indicator,
                breast_only_pattern=paired & breast & ~fly, fly_only_pattern=paired & fly & ~breast)


def control_design(data, units, pattern, adjust=True):
    age = (data.anchor_age[units]-13.5)/5.5
    design = np.column_stack([(data.season[units] == year).astype(float)
                              for year in range(FIRST_SEASON, LAST_SEASON+1)]
                             + [age, age**2, data.dates[units, 0], data.dates[units, 1]])
    controls = [j for j in (2, 3) if pattern & (1 << (j-2))] if adjust else []
    return design, controls


def weighted_residual(values, design, weights):
    root = np.sqrt(weights)
    coefficient = np.linalg.lstsq(design*root[:, None], values*root, rcond=1e-10)[0]
    return values-design@coefficient, coefficient


def association(data, values, mask, weights=None, adjust=True):
    weights = np.ones(data.nunit) if weights is None else weights
    rx, ry = np.zeros(data.nunit), np.zeros(data.nunit)
    pattern = (data.counts[:, 2] > 0).astype(int) + 2*(data.counts[:, 3] > 0)
    # Missingness patterns have separate slopes and intercepts. No target
    # value is used to fill a missing breast or fly measure.
    for pat in range(4):
        units = np.flatnonzero(mask & (pattern == pat))
        if not len(units):
            continue
        nuisance, controls = control_design(data, units, pat, adjust)
        design = np.column_stack([nuisance, values[units][:, controls]])
        rx[units], _ = weighted_residual(values[units, 0], design, weights[units])
        ry[units], _ = weighted_residual(values[units, 1], design, weights[units])
    xx, yy = np.sum(weights[mask]*rx[mask]**2), np.sum(weights[mask]*ry[mask]**2)
    if min(xx, yy) <= 1e-15:
        raise ValueError('No residual variation')
    xy = np.sum(weights[mask]*rx[mask]*ry[mask])
    return dict(adjusted_r=float(xy/np.sqrt(xx*yy)), conditional_log_slope=float(xy/xx),
                first_residual_sd=float(np.sqrt(xx/weights[mask].sum())),
                second_residual_sd=float(np.sqrt(yy/weights[mask].sum())))


def coverage(data, mask, rule):
    ii = np.flatnonzero(mask[data.unit])
    chosen = np.flatnonzero(mask)
    pattern = (data.counts[:, 2] > 0).astype(int) + 2*(data.counts[:, 3] > 0)
    gap = np.abs(data.dates[chosen, 0]-data.dates[chosen, 1])*365.25
    best = rule == 'season_bests'
    return dict(rule=rule, supporting_race_observations=len(ii),
                race_observations=int(np.sum(data.counts[chosen] > 0)) if best else len(ii),
                target_race_observations=2*len(chosen) if best else int(np.sum(data.stroke[ii] < 2)),
                indicator_race_observations=int(np.sum(data.counts[chosen, 2:] > 0)) if best else int(np.sum(data.stroke[ii] >= 2)),
                swimmer_seasons=len(chosen), unique_swimmers=len(set(data.person[ii])),
                meets=len(set(data.meet[ii])),
                peer_groups=len({(r['season'], r['age'], r['stroke']) for r in (data.rows[i] for i in ii)}),
                paired_season_age_groups=len({(data.season[u], data.anchor_age[u]) for u in chosen}),
                no_indicator=int(np.sum(pattern[chosen] == 0)), breast_only=int(np.sum(pattern[chosen] == 1)),
                fly_only=int(np.sum(pattern[chosen] == 2)), both_indicators=int(np.sum(pattern[chosen] == 3)),
                meet_date_only_races=sum(not data.rows[i]['exact_date'] for i in ii),
                median_free_back_gap_days=float(np.median(gap)),
                p90_free_back_gap_days=float(np.quantile(gap, .9)),
                minimum_age=min(data.rows[i]['age'] for i in ii),
                maximum_age=max(data.rows[i]['age'] for i in ii))


def point_estimates(data):
    residual, diagnostics = data.normalize()
    values = data.aggregate(residual)
    no_meet, _ = data.normalize(correct_meets=False)
    unpooled, _ = data.normalize(meet_sd=None)
    selections = masks(data)
    results = []
    for rule in RULES:
        current = (data.aggregate(residual, best=True) if rule == 'season_bests' else
                   data.aggregate(no_meet) if rule == 'season_no_meet_correction' else values)
        if rule == 'season_unpooled_meet_correction':
            current = data.aggregate(unpooled)
        mask = selections[rule]
        result = coverage(data, mask, rule)
        result.update(association(data, current, mask, adjust=rule != 'all_pairs_unadjusted'))
        result['unadjusted_same_sample_r'] = association(data, current, mask, adjust=False)['adjusted_r']
        results.append(result)
    return results, values, residual, diagnostics


def bootstrap(data, repetitions, seed):
    rng = np.random.default_rng(seed)
    selections = masks(data)
    draws = {rule: [] for rule in RULES}
    for b in range(repetitions):
        pw = rng.exponential(size=len(data.person_lookup))
        mw = rng.exponential(size=len(data.meet_lookup))
        multiplier = pw[data.person]*mw[data.meet]
        residual, _ = data.normalize(multiplier)
        values = data.aggregate(residual, multiplier)
        no_meet, _ = data.normalize(multiplier, correct_meets=False)
        unpooled, _ = data.normalize(multiplier, meet_sd=None)
        weights = data.seasonal_weights(pw, mw)
        for rule in RULES:
            current = (data.aggregate(residual, multiplier, best=True) if rule == 'season_bests' else
                       data.aggregate(no_meet, multiplier) if rule == 'season_no_meet_correction' else values)
            if rule == 'season_unpooled_meet_correction':
                current = data.aggregate(unpooled, multiplier)
            value = association(data, current, selections[rule], weights,
                                adjust=rule != 'all_pairs_unadjusted')['adjusted_r']
            draws[rule].append(value)
        if (b+1) % 50 == 0:
            print(f'  bootstrap {b+1}/{repetitions}', flush=True)
    return draws


def reliability(data, residual, mask):
    halves = []
    for half in (0, 1):
        w = data.base_weight*(data.half == half)
        denom = np.bincount(data.role, weights=w, minlength=data.role_count)
        val = divide(np.bincount(data.role, weights=w*residual, minlength=data.role_count), denom)
        val[denom == 0] = np.nan
        halves.append(val.reshape(-1, 4))
    output = []
    for j, stroke in enumerate(STROKES):
        keep = mask & np.isfinite(halves[0][:, j]) & np.isfinite(halves[1][:, j])
        r = float(np.corrcoef(halves[0][keep, j], halves[1][keep, j])[0, 1])
        output.append(dict(stroke=stroke, repeated_meet_swimmer_seasons=int(keep.sum()),
                           split_half_r=r, spearman_brown_heuristic=2*r/(1+r),
                           half_difference_rmse_log=float(np.sqrt(np.mean((halves[0][keep, j]-halves[1][keep, j])**2)))))
    return output


def cross_validate(data, folds, seed):
    rng = np.random.default_rng(seed)
    assignments = np.arange(len(data.person_lookup)) % folds
    rng.shuffle(assignments)
    selection = masks(data)['season_any_indicator']
    pattern = (data.counts[:, 2] > 0).astype(int) + 2*(data.counts[:, 3] > 0)
    actual, basic, extended, gap = [], [], [], []
    for fold in range(folds):
        training = assignments[data.person] != fold
        residual, _ = data.normalize(training=training)
        values = data.aggregate(residual)
        train = selection & (assignments[data.unit_person] != fold)
        test = selection & ~train
        for pat in (1, 2, 3):
            tr, te = np.flatnonzero(train & (pattern == pat)), np.flatnonzero(test & (pattern == pat))
            design_tr, controls = control_design(data, tr, pat)
            design_te, _ = control_design(data, te, pat)
            ztr = np.column_stack([design_tr, values[tr][:, controls]])
            zte = np.column_stack([design_te, values[te][:, controls]])
            _, b0 = weighted_residual(values[tr, 1], ztr, np.ones(len(tr)))
            _, b1 = weighted_residual(values[tr, 1], np.column_stack([ztr, values[tr, 0]]), np.ones(len(tr)))
            actual.extend(values[te, 1]); basic.extend(zte@b0)
            extended.extend(np.column_stack([zte, values[te, 0]])@b1)
            gap.extend(np.abs(data.dates[te, 0]-data.dates[te, 1])*365.25)
    actual, basic, extended, gap = map(np.asarray, (actual, basic, extended, gap))
    output = []
    for label, keep in [('all', np.ones(len(actual), bool)), ('gap_at_most_30d', gap <= 30), ('gap_over_30d', gap > 30)]:
        mse0, mse1 = np.mean((actual[keep]-basic[keep])**2), np.mean((actual[keep]-extended[keep])**2)
        output.append(dict(group=label, held_out_swimmer_seasons=int(keep.sum()),
                           skill_only_rmse_log=float(np.sqrt(mse0)), with_free_rmse_log=float(np.sqrt(mse1)),
                           mse_reduction_fraction=float(1-mse1/mse0),
                           rmse_reduction_fraction=float(1-np.sqrt(mse1/mse0))))
    return output


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-dir', type=Path, required=True)
    parser.add_argument('--bootstrap', type=int, default=400)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--seed', type=int, default=20261003)
    parser.add_argument('--verify', action='store_true', help='Recompute and compare aggregate numerical files without replacing them')
    args = parser.parse_args()
    if args.bootstrap < 200:
        parser.error('Use at least 200 draws for the final analysis')
    parent = args.analysis_dir.resolve()
    manifest = json.loads((parent/'manifest.json').read_text())
    source = Path(manifest['input'])
    if digest(source) != manifest['sha256']:
        raise ValueError('Frozen source hash mismatch')
    races, audit = select_races(source)
    results, accuracy, stability, calibration = [], [], [], []
    season_coverage = []
    for i, (course, sex) in enumerate(STRATA):
        data = SeasonData([r for r in races if (r['course'], r['sex']) == (course, sex)])
        print(f'{course}/{sex}: {data.n} reference races, {data.nunit} swimmer-seasons', flush=True)
        current, values, residual, diagnostics = point_estimates(data)
        repeated, _, _, _ = point_estimates(data)
        assert current == repeated, 'Point-estimate reproduction failed'
        for r in current:
            print(r['rule'], r['swimmer_seasons'], round(r['adjusted_r'], 4), flush=True)
        draws = bootstrap(data, args.bootstrap, args.seed+i*10000) if args.bootstrap else None
        for r in current:
            if draws:
                boots = np.array(draws[r['rule']])
                r.update(ci_low=float(np.quantile(boots, .025)), ci_high=float(np.quantile(boots, .975)),
                         bootstrap_se=float(np.std(boots, ddof=1)), bootstrap_repetitions=len(boots))
                fisher = np.arctanh(np.clip(boots, -.999999, .999999))
                r['fisher_equivalent_n_heuristic'] = float(3+1/np.var(fisher, ddof=1))
            results.append(dict(course=course, sex=sex, **r))
        primary = masks(data)['season_any_indicator']
        accuracy.extend(dict(course=course, sex=sex, kind='split_half', **r) for r in reliability(data, residual, primary))
        stability.extend(dict(course=course, sex=sex, **r) for r in cross_validate(data, args.folds, args.seed+i))
        calibration.extend(dict(course=course, sex=sex, **r) for r in diagnostics)
        for year in range(FIRST_SEASON, LAST_SEASON+1):
            yy = [r for r in data.rows if r['season'] == year]
            season_coverage.append(dict(course=course, sex=sex, season=f'{year}-{year+1}', races=len(yy),
                                        first_date=date.fromordinal(min(r['day'] for r in yy)).isoformat(),
                                        last_date=date.fromordinal(max(r['day'] for r in yy)).isoformat(),
                                        unique_swimmers=len({r['person'] for r in yy}), meets=len({r['meet'] for r in yy})))
    out = parent/'seasonal_free_back'
    out.mkdir(exist_ok=True)
    # Accuracy tables have different schemas; keep them in separate files.
    numerical = {'results.csv': results, 'reliability.csv': accuracy, 'prediction_accuracy.csv': stability,
                 'meet_calibration.csv': calibration, 'season_coverage.csv': season_coverage}
    from swimresearch.analysis.seasonal_free_back_report import narrow_comparison
    numerical['narrow_comparison.csv'] = narrow_comparison(parent, races)
    if args.verify:
        for filename, rows in numerical.items():
            original = list(csv.DictReader((out/filename).open()))
            assert len(original) == len(rows), filename
            for saved, fresh in zip(original, rows):
                for key, value in fresh.items():
                    if isinstance(value, (int, float)):
                        np.testing.assert_allclose(float(saved[key]), value, rtol=1e-10, atol=1e-12)
                    else:
                        assert saved[key] == str(value), (filename, key)
        print('VERIFIED: all aggregate numerical outputs reproduce from the frozen source.', flush=True)
        (out/'reproduction.json').write_text(json.dumps(dict(source_sha256=manifest['sha256'],
                                                           verified_files=list(numerical), bootstrap=args.bootstrap,
                                                           folds=args.folds, seed=args.seed), indent=2)+'\n')
        return
    for filename, rows in numerical.items():
        write_csv(out/filename, rows)
    summary = dict(source_sha256=manifest['sha256'], source_input=str(source), audit=audit,
                   analysis_date='2026-10-03', first_season='2021-09-01', final_season_end='2026-08-31',
                   season_rule='September 1 through August 31, five predefined seasons; no cross-season matching',
                   bootstrap=args.bootstrap, seed=args.seed, cv_folds=args.folds,
                   primary_rule='season_any_indicator', missing_indicators='Separate observed-pattern regressions; no imputation',
                   weighting='Equal swimmer-season; equal meets within each stroke; equal races within meet',
                   meet_working_sd_log=.05,
                   uncertainty='Crossed swimmer/meet exponential multiplier bootstrap, refitting normalization, meet calibration, seasonal scores and skill regressions')
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2), flush=True)
    from swimresearch.analysis.seasonal_free_back_report import build_report
    build_report(parent)


if __name__ == '__main__':
    main()
