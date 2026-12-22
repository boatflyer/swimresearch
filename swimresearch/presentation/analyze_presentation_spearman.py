"""Rank correlation of adjusted scores for the deck's fixed Girls SCY cohort.

Refit the existing age/meet/season/skill model under crossed swimmer/meet
weights, then rank its free/back residuals. This is Spearman correlation of
adjusted residuals, not the conventional partial-Spearman model fitted to ranks.
Only aggregate results and bootstrap draws are exported. Frozen outputs remain
unchanged; no independent-race p-value or multiple-testing adjustment is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr, t

from swimresearch.analysis.analyze_seasonal_free_back import (
    SeasonData, control_design, masks, select_races, weighted_residual,
)
from swimresearch.research_storage import digest
from swimresearch.presentation.seasonal_presentation_evidence import read


def weighted_midrank(values, weights):
    """Mid-distribution ranks for the bootstrap's weighted empirical sample."""
    order = np.argsort(values, kind='stable')
    v, w = values[order], weights[order]
    starts = np.r_[0, np.flatnonzero(v[1:] != v[:-1])+1]
    group_weight = np.add.reduceat(w, starts)
    group_rank = (np.cumsum(group_weight)-group_weight/2)/weights.sum()
    ranks = np.empty(len(values))
    ranks[order] = np.repeat(group_rank, np.diff(np.r_[starts, len(values)]))
    return ranks


def correlation(x, y, w):
    x = x-np.average(x, weights=w)
    y = y-np.average(y, weights=w)
    return float(np.sum(w*x*y)/np.sqrt(np.sum(w*x*x)*np.sum(w*y*y)))


def statistics(data, values, units, weights, adjust):
    nuisance, controls = control_design(data, units, 3)
    design = np.column_stack([nuisance, values[units][:, controls]]) if adjust else nuisance
    w = weights[units]
    x, _ = weighted_residual(values[units, 0], design, w)
    y, _ = weighted_residual(values[units, 1], design, w)
    return (correlation(x, y, w),
            correlation(weighted_midrank(x, w), weighted_midrank(y, w), w), x, y)


def add_p_values(record, draws):
    """Approximate two-sided Fisher-z Wald tests using crossed-refit variance.

    A Student-t reference with the smaller cluster count minus one reduces
    reliance on a normal reference. This is a model-based approximation, not
    an exact permutation test or the empirical frequency of bootstrap tails.
    """
    df = min(record['unique_swimmers'], record['meets'])-1
    assert draws.shape == (record['bootstrap_repetitions'], 2, 2)
    assert np.all(np.abs(draws) < 1)
    for stage, result in enumerate(record['results']):
        for k, metric in enumerate(('pearson', 'spearman')):
            estimate = result['pearson_r' if k == 0 else 'spearman_rho']
            se = float(np.std(np.arctanh(draws[:, stage, k]), ddof=1))
            statistic = float(np.arctanh(estimate)/se)
            result.update({f'{metric}_fisher_z_bootstrap_se': se,
                           f'{metric}_wald_t': statistic,
                           f'{metric}_p_value_approx': float(2*t.sf(abs(statistic), df))})
    record['p_value_method'] = (
        'Approximate two-sided Fisher-z Wald test: t = atanh(estimate) / '
        'SD(atanh(crossed-bootstrap estimates)); reference Student t with '
        f'df = min({record["unique_swimmers"]} swimmers, {record["meets"]} meets) - 1 = {df}. '
        'The 400 refits account for shared swimmers and meets and refit all estimation stages. '
        'These small p-values extrapolate a model-based reference tail; they are not exact '
        'permutation p-values or empirically resolved tail probabilities from 400 draws. '
        'No multiple-testing adjustment is applied.'
    )
    record['p_value_df'] = df
    record['inference'] = (
        'Pointwise percentile 95% intervals and approximate two-sided Fisher-z Wald p-values '
        'using crossed swimmer/meet refit variance. Independence of individual races is not assumed.'
    )
    record['method_sources'] = list(dict.fromkeys(record['method_sources'] + [
        'https://www.stata.com/manuals/rregress.pdf',
        'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html',
    ]))
    return record


def update_saved_p_values(study):
    output = study/'presentation/calculations'
    path = output/'spearman_adjusted_results.json'
    record = json.loads(path.read_text())
    assert record['input_results_sha256'] == hashlib.sha256((study/'results.csv').read_bytes()).hexdigest()
    draws = np.load(output/'spearman_swimmer_meet_draws.npz')['draws']
    add_p_values(record, draws)
    path.write_text(json.dumps(record, indent=2)+'\n')
    for result in record['results']:
        print('After skill controls' if result['skill_adjusted'] else 'Before skill controls',
              'Pearson p:', result['pearson_p_value_approx'],
              'Spearman p:', result['spearman_p_value_approx'], flush=True)


def run(study, repetitions, seed):
    parent = study.parent
    manifest = json.loads((parent/'manifest.json').read_text())
    source = Path(manifest['input'])
    assert digest(source) == manifest['sha256']
    races, _ = select_races(source)
    data = SeasonData([r for r in races if (r['course'], r['sex']) == ('Y', 'F')])
    units = np.flatnonzero(masks(data)['season_both_indicators'])
    base, _ = data.normalize()
    values = data.aggregate(base)
    points = []
    for adjust in (False, True):
        pearson, spearman, x, y = statistics(data, values, units, np.ones(data.nunit), adjust)
        np.testing.assert_allclose(spearman, spearmanr(x, y).statistic, atol=1e-12)
        np.testing.assert_allclose(spearman, np.corrcoef(rankdata(x), rankdata(y))[0, 1], atol=1e-12)
        points.append({'skill_adjusted': adjust, 'pearson_r': pearson, 'spearman_rho': spearman})
    density = json.loads((study/'presentation/calculations/same_swimmers_density.json').read_text())
    for point, old in zip(points, density):
        np.testing.assert_allclose(point['pearson_r'], old['r'], atol=1e-12)
    draws = np.zeros((repetitions, 2, 2))
    rng = np.random.default_rng(seed)
    for b in range(repetitions):
        pw = rng.exponential(size=len(data.person_lookup))
        mw = rng.exponential(size=len(data.meet_lookup))
        multiplier = pw[data.person]*mw[data.meet]
        race_residual, _ = data.normalize(multiplier)
        scores = data.aggregate(race_residual, multiplier)
        weights = data.seasonal_weights(pw, mw)
        for j, adjust in enumerate((False, True)):
            draws[b, j, :] = statistics(data, scores, units, weights, adjust)[:2]
        if (b+1) % 50 == 0:
            print(f'Crossed swimmer/meet refits: {b+1}/{repetitions}', flush=True)
    for j, point in enumerate(points):
        for k, metric in enumerate(('pearson', 'spearman')):
            low, high = np.quantile(draws[:, j, k], (.025, .975))
            point.update({f'{metric}_ci_low': float(low), f'{metric}_ci_high': float(high),
                          f'{metric}_bootstrap_se': float(np.std(draws[:, j, k], ddof=1)),
                          f'{metric}_significant_5pct': bool(low > 0 or high < 0)})
    saved = next(r for r in read(study/'results.csv')
                 if (r['course'], r['sex'], r['rule']) == ('Y', 'F', 'season_both_indicators'))
    if repetitions == 400 and seed == 20261003:
        for new, old in [('pearson_ci_low', 'ci_low'), ('pearson_ci_high', 'ci_high'),
                         ('pearson_bootstrap_se', 'bootstrap_se')]:
            np.testing.assert_allclose(points[1][new], float(saved[old]), atol=1e-10)
    output = study/'presentation/calculations'
    output.mkdir(exist_ok=True)
    np.savez_compressed(output/'spearman_swimmer_meet_draws.npz', draws=draws)
    record = {
        'source_sha256': manifest['sha256'], 'course': 'Y', 'sex': 'F',
        'cohort': 'same Girls SCY both-indicator cohort already used by the density plot',
        'records': len(units), 'unique_swimmers': int(saved['unique_swimmers']),
        'meets': int(saved['meets']), 'bootstrap_repetitions': repetitions, 'seed': seed,
        'definition': 'Spearman correlation of free/back residuals after the existing log-score adjustment. '
                      'Bootstrap ranks use the weighted empirical mid-distribution; unit weights reproduce ordinary Spearman.',
        'inference': 'Pointwise percentile 95% intervals from crossed swimmer/meet multiplier refits of all stages. '
                     'Zero exclusion supports approximate two-sided significance at alpha=0.05 under the model. '
                     'Independent-observation and exact permutation p-values are not used.',
        'limitations': 'Ranks do not remove all latent ability. This is rank correlation of fitted residuals, '
                       'not conventional partial Spearman fitted on ranks. Selection and model errors remain. '
                       '400-draw quantiles have Monte Carlo uncertainty.',
        'method_sources': ['https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html',
                           'https://arxiv.org/abs/1106.2125'],
        'results': points,
        'input_results_sha256': hashlib.sha256((study/'results.csv').read_bytes()).hexdigest(),
    }
    add_p_values(record, draws)
    (output/'spearman_adjusted_results.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-dir', type=Path, required=True)
    parser.add_argument('--bootstrap', type=int, default=400)
    parser.add_argument('--seed', type=int, default=20261003)
    parser.add_argument('--p-values-only', action='store_true',
                        help='Use saved crossed-refit draws without repeating the bootstrap.')
    args = parser.parse_args()
    if args.p_values_only:
        update_saved_p_values(args.study_dir.resolve())
    else:
        run(args.study_dir.resolve(), args.bootstrap, args.seed)
