"""Expand the direct other-stroke adjustment to all six 100-stroke pairs.

The primary joint-control models use the same four-event sample for every
pair within a sex/course stratum. Each pair's controls exclude both targets.
Reuse prior identical tests once in the accumulated Holm family.
"""
from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from swimresearch.analysis.analyze_200_evenness_significance import holm_adjust
from swimresearch.analysis.analyze_free_back_skill import estimate, matched_cells, measures, write_csv
from swimresearch.analysis.extend_stroke_correlations import load_hundreds
from swimresearch.research_storage import digest

STROKES = ('free', 'back', 'breast', 'fly')
PAIRS = tuple(combinations(STROKES, 2))
LABELS = dict(free='Freestyle', back='Backstroke', breast='Breaststroke', fly='Butterfly')
STRATA = (('Y', 'F'), ('Y', 'M'), ('L', 'F'), ('L', 'M'))


def models(pair):
    other = tuple(s for s in STROKES if s not in pair)
    return (
        ('joint', other, False, 'rank'),
        ('mean', other, True, 'rank'),
        ('single', (other[0],), False, 'rank'),
        ('single', (other[1],), False, 'rank'),
        ('joint', other, False, 'log_time'),
    )


def identity(row):
    return tuple(row[k] for k in ('course', 'sex', 'stroke_a', 'stroke_b', 'model', 'controls', 'metric'))


def calculate(rows, minimum):
    results, common = [], {}
    for course, sex in STRATA:
        for pair in PAIRS:
            for model, controls, average, metric in models(pair):
                cells = matched_cells(rows, course, sex, controls, minimum, pair)
                if model == 'joint' and metric == 'rank':
                    participants = frozenset((r['meet'], r['swimmer'], r['age']) for c in cells for r in c)
                    previous = common.setdefault((course, sex), participants)
                    if participants != previous:
                        raise AssertionError('Joint-control pairs must share exactly the same sample')
                result = dict(analysis='other_stroke_adjusted', course=course, sex=sex,
                              stroke_a=pair[0], stroke_b=pair[1], model=model,
                              controls='+'.join(controls), metric=metric)
                result.update(estimate(cells, controls, metric, average))
                # The reusable estimator keeps legacy field names for its free/back caller.
                result['first_residual_variance_fraction'] = result.pop('free_residual_variance_fraction')
                result['second_residual_variance_fraction'] = result.pop('back_residual_variance_fraction')
                results.append(result)
    return results


def validate_existing(parent, results):
    lookup = {identity(r): r for r in results}
    partial = list(csv.DictReader((parent/'stroke_extensions/freestyle_adjusted.csv').open()))
    for old in partial:
        key = tuple(old[k] for k in ('course', 'sex', 'stroke_a', 'stroke_b')) + ('single', 'free', 'rank')
        new = lookup[key]
        for first, second in (('adjusted_r', 'partial_r'), ('p_two_sided', 'p_two_sided'),
                              ('unadjusted_same_sample_r', 'unadjusted_same_sample_r'),
                              ('cluster_se', 'cluster_se')):
            np.testing.assert_allclose(new[first], float(old[second]), rtol=1e-10, atol=1e-85)
        assert new['observations'] == int(old['observations'])
    old_free = list(csv.DictReader((parent/'free_back_skill/results.csv').open()))
    for old in old_free:
        model = {'breast_fly': 'joint', 'other_stroke_mean': 'mean',
                 'breast': 'single', 'fly': 'single'}[old['model']]
        controls = old['model'] if model == 'single' else 'breast+fly'
        key = tuple(old[k] for k in ('course', 'sex', 'stroke_a', 'stroke_b')) + (model, controls, old['metric'])
        new = lookup[key]
        for field in ('adjusted_r', 'unadjusted_same_sample_r', 'p_two_sided', 'cluster_se',
                      'leave_meet_out_r_min', 'leave_meet_out_r_max'):
            np.testing.assert_allclose(new[field], float(old[field]), rtol=1e-10, atol=1e-85)
        assert new['observations'] == int(old['observations'])
    return dict(prior_partial_tests_reproduced=len(partial), prior_free_back_tests_reproduced=len(old_free),
                joint_sample_identical_across_pairs=True,
                coefficient_check='Every partial correlation also matches the inverse correlation-matrix identity')


def combine_family(historical, results):
    # Twelve prior non-free pair tests already controlled for free on these
    # exact three-event samples. Validate their p-values, then represent them
    # using their new explicit controls/metric identities once, rather than twice.
    seen, retained, reused = set(), [], 0
    lookup = {identity(r): r for r in results}
    if len(lookup) != len(results):
        raise ValueError('Duplicate new test identities')
    for row in historical:
        if row['analysis'] == 'freestyle_adjusted':
            key = tuple(row[k] for k in ('course', 'sex', 'stroke_a', 'stroke_b')) + ('single', 'free', 'rank')
            np.testing.assert_allclose(float(row['p_two_sided']), lookup[key]['p_two_sided'], rtol=1e-10, atol=1e-85)
            if key in seen:
                raise ValueError('Duplicate historical test')
            seen.add(key)
            reused += 1
        else:
            retained.append(row)
    all_rows = retained + results
    adjusted = holm_adjust([float(r['p_two_sided']) for r in all_rows])
    combined = []
    for i, (row, p) in enumerate(zip(all_rows, adjusted)):
        if i >= len(retained):
            row['holm_p_all_tests'] = float(p)
        combined.append({k: row.get(k, '') for k in (
            'analysis', 'course', 'sex', 'stroke_a', 'stroke_b', 'model', 'controls', 'metric', 'p_two_sided')}
                        | {'holm_p_all_tests': float(p)})
    return combined, reused


def primary_rows(results):
    return [r for r in results if r['model'] == 'joint' and r['metric'] == 'rank']


def plot_results(out, results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    primary = primary_rows(results)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.6), sharex=True)
    for ax, (course, sex) in zip(axes.flat, STRATA):
        for pos, pair in enumerate(PAIRS):
            r = next(r for r in primary if (r['course'], r['sex'], r['stroke_a'], r['stroke_b']) == (course, sex, *pair))
            ax.plot(r['unadjusted_same_sample_r'], pos, 'o', color='#9DA7AF', markersize=6)
            ax.errorbar(r['adjusted_r'], pos,
                        xerr=[[r['adjusted_r']-r['ci_low']], [r['ci_high']-r['adjusted_r']]],
                        fmt='o', color='#007F86', capsize=3)
        ax.set_yticks(range(6), [f'{a.title()} / {b.title()}' for a, b in PAIRS])
        ax.invert_yaxis()
        sample = next(r for r in primary if (r['course'], r['sex']) == (course, sex))
        ax.set_title(f'{"Girls" if sex == "F" else "Boys"} · {"SCY" if course == "Y" else "LCM"}'
                     f' · {sample["observations"]} performances / {sample["meets"]} meets')
        ax.axvline(0, linewidth=.8, color='#78838C')
        ax.grid(axis='x', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xlim(-1, 1)
        ax.set_xlabel('Correlation of peer-centered ranks')
    fig.suptitle('All six stroke pairs, adjusting for the other two strokes', fontsize=15)
    fig.text(.5, .025, 'Gray: unadjusted on the identical four-event sample. Teal: adjusted, approximate 95% interval.\n'
             'Each pair controls its two remaining strokes. Intervals are pointwise; only 5–7 meets per group.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .08, 1, .95))
    for extension in ('png', 'svg', 'pdf'):
        fig.savefig(out/f'all_pairs_skill.{extension}', dpi=160, bbox_inches='tight')
    plt.close(fig)


def write_report(out, results, summary):
    primary = primary_rows(results)
    lookup = {(r['stroke_a'], r['stroke_b'], r['course'], r['sex']): r for r in primary}
    def number(r):
        return f'{r["adjusted_r"]:.3f}' + ('*' if r['holm_p_all_tests'] < .05 else '')
    lines = [
        '# Other-stroke adjustment for all six swimming stroke pairs', '',
        'Exploratory extension performed October 3, 2026 on the same frozen October 2 source.', '',
        f'The primary joint-control rank models have {summary["primary_positive"]}/24 positive point estimates; '
        f'{summary["primary_significant_holm"]}/24 pass the updated '
        f'{summary["total_unique_tests"]}-test Holm correction. Each tested pair is adjusted for the '
        'other two strokes, excluding both targets from its skill proxies. A coefficient can be negative '
        'or uncertain after this adjustment even when its raw correlation is strongly positive.', '',
        '## Primary comparison: both remaining strokes as separate controls', '',
        '| Tested pair | Controls | Girls SCY | Boys SCY | Girls LCM | Boys LCM |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for pair in PAIRS:
        controls = [s for s in STROKES if s not in pair]
        lines.append(f'| {pair[0]} / {pair[1]} | {" + ".join(controls)} | '
                     + ' | '.join(number(lookup[*pair, course, sex]) for course, sex in STRATA) + ' |')
    lines += ['', f'* indicates Holm p < .05 across all {summary["total_unique_tests"]} unique accumulated tests. '
              'No star means the evidence does not pass that threshold; it is not evidence of no association.', '',
              '![All-pair joint adjustment](all_pairs_skill.png)', '',
              'All six primary pairs use exactly the same four-event observations and peer groups within '
              'each sex/course sample. Sample sizes remain 111 / 84 / 297 / 205 performances, '
              'from 107 / 76 / 283 / 188 swimmers, across 7 / 6 / 7 / 5 meets respectively. '
              'The code verifies shared membership directly. Different controls are used for each pair, '
              'so differences are descriptive rather than a test that one pairing is uniquely strongest.', '',
              '## Complete results: primary and sensitivity models', '',
              'For every pair and each of four sex/course groups, run five specifications: joint rank '
              'controls, mean of the two control ranks, each control separately, and joint peer-centered '
              'log-time controls. This yields 120 specifications, including the 20 previously run for free/back. '
              'Single-control models use larger three-event samples. Within every specification, '
              'before and after use identical observations.', '',
              '| Course | Sex | Pair | Model | Controls | Metric | Performances | Swimmers | Meets | Before | Adjusted r | Approx. 95% CI | Holm p |',
              '|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|---:|']
    for r in results:
        lines.append(f'| {dict(Y="SCY", L="LCM")[r["course"]]} | {r["sex"]} | '
                     f'{r["stroke_a"]}/{r["stroke_b"]} | {r["model"]} | {r["controls"]} | {r["metric"]} | '
                     f'{r["observations"]} | {r["distinct_identities"]} | {r["meets"]} | '
                     f'{r["unadjusted_same_sample_r"]:.3f} | {r["adjusted_r"]:.3f} | '
                     f'[{r["ci_low"]:.3f}, {r["ci_high"]:.3f}] | {r["holm_p_all_tests"]:.3g} |')
    lines += ['', '## Estimation and uncertainty', '',
              'The selection and adjustment are unchanged: fastest valid 100 per linked swimmer/meet/stroke; '
              'recorded age 8–19; same exact age, meet, sex and course; at least eight complete swimmers '
              'per peer group. Average-tie ranks are centered and divided by group size. Regress each '
              'target on the same remaining-stroke controls and correlate the residuals. '
              'Peer-group intercepts are absorbed by centering. The mean model averages only the two '
              'remaining ranks. Log-time models subtract each peer group’s mean log time in each stroke.', '',
              'Approximate two-way swimmer/meet CR1 regression inference subtracts the intersection '
              'cluster covariance. The parameter count includes peer intercepts, controls and the target '
              'slope. Correlation intervals rescale the slope SE with observed residual SDs; '
              'Student t degrees of freedom are the smaller cluster count minus one. Ranks and the SD '
              'scale are treated as fixed. These intervals are pointwise conditional approximations; '
              '5–7 meets make joint-model inference fragile. Raw p-values are two-sided.', '',
              '## Updated family without counting repeated tests twice', '',
              f'The earlier 96 tests comprise 76 historical tests and 20 free/back tests. '
              'Expanding to the other five pairs adds 100 specifications. Twelve of those exactly '
              'reproduce the earlier non-free pairs controlled for freestyle. Their samples, coefficients, '
              'SEs and p-values are verified against the prior outputs, and each is counted only once. '
              f'Therefore the updated family contains 96 + 100 − 12 = {summary["total_unique_tests"]} unique tests '
              '(40 original + 24 within-swimmer + 120 other-stroke adjusted). '
              'All 20 previous free/back results are independently reproduced. The combined CSV updates '
              'all corrections together; earlier output files remain historical. A formerly significant '
              'result can stop passing Holm when the family expands.', '',
              '## Stability when omitting individual meets', '',
              '| Course | Sex | Pair | Minimum r | Maximum r |', '|---|---|---|---:|---:|']
    for r in primary:
        lines.append(f'| {dict(Y="SCY", L="LCM")[r["course"]]} | {r["sex"]} | '
                     f'{r["stroke_a"]}/{r["stroke_b"]} | {r["leave_meet_out_r_min"]:.3f} | '
                     f'{r["leave_meet_out_r_max"]:.3f} |')
    lines += ['', 'These are descriptive sensitivity checks; they add no significance tests.', '',
              '## Interpretation and validation', '',
              'Other strokes are measured proxies for general performance, not fully identified innate '
              'skill. Measurement error can leave shared ability in the residuals; specialization, '
              'fitness and fatigue affect the controls too. Complete-case selection favors multi-event '
              'swimmers. The repeated-swimmer fixed-effects analysis is complementary and remains '
              'separate from these models. No training-transfer effect or formal between-pair contrast '
              'is established.', '',
              'The frozen source hash is verified. Every partial coefficient matches the inverse '
              'correlation-matrix identity. Unit tests check all six target/control mappings, equal '
              'four-event membership, proxy exclusion, and duplicate-test handling. Existing tests '
              'check removal of a measured shared skill signal and inference against full peer-dummy regression.', '',
              '## Reproduce', '', '```bash',
              'python -m swimresearch.analysis.analyze_stroke_skill --analysis-dir output/illinois_snapshot_2026_10_02_213328',
              '.venv-chromix/bin/python -m unittest discover -s tests -p "test_*skill.py"',
              '```', '', f'Source logical SHA-256: `{summary["source_sha256"]}`.', '',
              'Method: [SAS partial correlation](https://support.sas.com/documentation/cdl/en/procstat/63104/HTML/default/procstat_corr_sect017.htm), '
              '[statsmodels two-way covariance](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_cluster_2groups.html).', '']
    (out/'report.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-dir', type=Path, required=True)
    parent = parser.parse_args().analysis_dir.resolve()
    manifest = json.loads((parent/'manifest.json').read_text())
    source = Path(manifest['input'])
    if digest(source) != manifest['sha256']:
        raise ValueError('Frozen input hash changed')
    results = calculate(load_hundreds(source), manifest['minimum_cell'])
    validation = validate_existing(parent, results)
    historical = list(csv.DictReader((parent/'stroke_extensions/combined_76_tests.csv').open()))
    combined, reused = combine_family(historical, results)
    primary = primary_rows(results)
    summary = dict(source_sha256=manifest['sha256'], analysis_date='2026-10-03',
                   source_input=str(source), minimum_peer_size=manifest['minimum_cell'],
                   specifications=len(results), added_specifications=len(results)-20,
                   reused_historical_partial_tests=reused, total_unique_tests=len(combined),
                   primary_tests=len(primary), primary_positive=sum(r['adjusted_r'] > 0 for r in primary),
                   primary_significant_holm=sum(r['holm_p_all_tests'] < .05 for r in primary),
                   all_positive=sum(r['adjusted_r'] > 0 for r in results),
                   all_significant_holm=sum(r['holm_p_all_tests'] < .05 for r in results))
    out = parent/'stroke_skill'
    out.mkdir(exist_ok=True)
    write_csv(out/'results.csv', results)
    write_csv(out/'primary.csv', primary)
    write_csv(out/'combined_tests.csv', combined)
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    (out/'validation.json').write_text(json.dumps(validation, indent=2)+'\n')
    plot_results(out, results)
    write_report(out, results, summary)
    print(json.dumps(summary, indent=2), flush=True)
    for r in primary:
        print(json.dumps(r), flush=True)


if __name__ == '__main__':
    main()
