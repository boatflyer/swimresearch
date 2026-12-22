"""Test free/back association conditional on other-stroke performance.

Uses the frozen source and original selection/peer rules. The adjustment
variables exclude both tested strokes. They are skill proxies, not an identified
latent ability measure. Only aggregates are exported.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

from swimresearch.analysis.analyze_200_evenness_significance import holm_adjust
from swimresearch.analysis.analyze_expanded_significance import cluster_meat
from swimresearch.analysis.extend_stroke_correlations import coordinates, load_hundreds
from swimresearch.research_storage import digest


def matched_cells(rows, course, sex, controls, minimum=8, pair=('free', 'back')):
    if len(pair) != 2 or len(set(pair)) != 2 or set(pair) & set(controls):
        raise ValueError('Targets must be distinct and excluded from controls')
    people = defaultdict(dict)
    for row in rows:
        if row['stable'] and row['course'] == course and row['sex'] == sex:
            people[row['meet'], row['swimmer']][row['stroke']] = row
    groups = defaultdict(list)
    required = tuple(pair) + tuple(controls)
    for (meet, _), strokes in people.items():
        if not all(s in strokes for s in required):
            continue
        if len({strokes[s]['age'] for s in required}) != 1:
            continue
        first, second = (strokes[s] for s in pair)
        groups[meet, first['age']].append({
            **first, 'x': first['time'], 'y': second['time'],
            **{s: strokes[s]['time'] for s in controls},
        })
    return [c for c in groups.values() if len(c) >= minimum]


def measures(cells, controls, metric='rank', average=False):
    fields = ('x', 'y') + tuple(controls)
    if metric == 'rank':
        values = coordinates(cells, fields)
    elif metric == 'log_time':
        values = []
        for field in fields:
            parts = [np.log([r[field] for r in c]) for c in cells]
            values.append(np.concatenate([v-v.mean() for v in parts]))
    else:
        raise ValueError(f'Unknown metric: {metric}')
    x, y, *z = values
    z = np.column_stack(z)
    if average:
        z = z.mean(axis=1, keepdims=True)
    return x, y, z


def residual_association(x, y, z, people, meets, peer_groups):
    """FWL coefficient and two-way clustered inference, conditional on ranks.

    Peer intercepts are already removed from x/y/z. The SE rescales the
    regression slope SE by observed residual SDs; it is an approximate
    conditional interval for r, not a full sampling variance of a correlation.
    """
    if np.linalg.matrix_rank(z) != z.shape[1]:
        raise ValueError('Adjustment controls are collinear')
    xr = x - z @ np.linalg.lstsq(z, x, rcond=None)[0]
    yr = y - z @ np.linalg.lstsq(z, y, rcond=None)[0]
    xx, yy, xy = xr @ xr, yr @ yr, xr @ yr
    if min(xx, yy) <= 1e-12:
        raise ValueError('No residual performance variation')
    beta, r = xy/xx, xy/np.sqrt(xx*yy)
    score = xr * (yr-beta*xr)
    n, parameters = len(x), peer_groups + z.shape[1] + 1
    person_v, person_g = cluster_meat(score, people, n, parameters)
    meet_v, meet_g = cluster_meat(score, meets, n, parameters)
    both_v, _ = cluster_meat(score, list(zip(people, meets)), n, parameters)
    variance = (person_v + meet_v - both_v)/(xx*yy)
    if not np.isfinite(variance) or variance <= 0 or min(person_g, meet_g) < 3:
        raise ValueError('Insufficient clusters or nonpositive covariance')
    se, df = np.sqrt(variance), min(person_g, meet_g)-1
    half = t.ppf(.975, df)*se
    # Precision-matrix partial correlation is an independent algebraic check.
    inverse = np.linalg.inv(np.corrcoef(np.column_stack([x, y, z]).T))
    np.testing.assert_allclose(r, -inverse[0, 1]/np.sqrt(inverse[0, 0]*inverse[1, 1]), atol=1e-10)
    return dict(
        observations=n, distinct_identities=person_g, meets=meet_g,
        peer_groups=peer_groups, unadjusted_same_sample_r=float(np.corrcoef(x, y)[0, 1]),
        adjusted_r=float(r), conditional_slope=float(beta), cluster_se=float(se), df=df,
        ci_low=float(max(-1, r-half)), ci_high=float(min(1, r+half)),
        p_two_sided=float(2*t.sf(abs(r/se), df)),
        free_residual_variance_fraction=float(xx/(x@x)),
        back_residual_variance_fraction=float(yy/(y@y)),
        control_condition_number=float(np.linalg.cond(z)),
    )


def estimate(cells, controls, metric='rank', average=False):
    x, y, z = measures(cells, controls, metric, average)
    result = residual_association(
        x, y, z, [r['swimmer'] for c in cells for r in c],
        [r['meet'] for c in cells for r in c], len(cells),
    )
    # Check whether one meet determines the sign, without adding significance tests.
    dropped = []
    for meet in sorted({c[0]['meet'] for c in cells}):
        cx, cy, cz = measures([c for c in cells if c[0]['meet'] != meet], controls, metric, average)
        rx = cx-cz@np.linalg.lstsq(cz, cx, rcond=None)[0]
        ry = cy-cz@np.linalg.lstsq(cz, cy, rcond=None)[0]
        dropped.append(float(np.corrcoef(rx, ry)[0, 1]))
    result.update(leave_meet_out_r_min=min(dropped), leave_meet_out_r_max=max(dropped))
    return result


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(out, results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), sharex=True, sharey=True)
    labels = ['Girls · SCY', 'Boys · SCY', 'Girls · LCM', 'Boys · LCM']
    for ax, model, title in zip(axes, ('breast', 'fly', 'breast_fly'),
                              ('Adjust for breaststroke', 'Adjust for butterfly', 'Adjust for both')):
        selected = [r for r in results if r['model'] == model and r['metric'] == 'rank']
        for pos, row in enumerate(selected):
            ax.plot(row['unadjusted_same_sample_r'], pos, 'o', color='#9DA7AF', markersize=7)
            ax.errorbar(row['adjusted_r'], pos,
                        xerr=[[row['adjusted_r']-row['ci_low']], [row['ci_high']-row['adjusted_r']]],
                        fmt='o', color='#007F86', capsize=4)
        ax.set_title(title, fontsize=12)
        ax.axvline(0, color='#89939C', linewidth=.8)
        ax.set_xlim(-.1, 1)
        ax.set_xlabel('Free/back rank correlation')
        ax.grid(axis='x', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_yticks(range(4), labels)
    axes[0].invert_yaxis()
    fig.suptitle('Freestyle–backstroke association after other-stroke adjustment', fontsize=14)
    fig.text(.5, .025, 'Gray: before adjustment on the same sample. Teal: adjusted, approximate 95% interval.\n'
             'Both-stroke samples contain only 5–7 meets. Other strokes are imperfect skill proxies.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .1, 1, .92))
    for extension in ('png', 'svg', 'pdf'):
        fig.savefig(out/f'free_back_skill.{extension}', dpi=180, bbox_inches='tight')
    plt.close(fig)


def write_report(out, results, summary, within):
    primary = [r for r in results if r['metric'] == 'rank' and r['model'] == 'breast_fly']
    separate = [r for r in results if r['metric'] == 'rank' and r['model'] in ('breast', 'fly')]
    npositive = sum(r['adjusted_r'] > 0 for r in primary)
    nsignificant = sum(r['holm_p_all_tests'] < .05 for r in primary)
    lines = [
        '# Is better freestyle associated with better backstroke beyond other-stroke performance?', '',
        'Exploratory follow-up, October 3, 2026, using the frozen October 2 source. '
        'The question is tested directly; a positive conclusion was not imposed on the analysis.', '',
        '## Findings', '',
        f'After jointly adjusting for breaststroke and butterfly rank, free/back association is positive '
        f'in {npositive}/4 sex/course groups; {nsignificant}/4 pass Holm correction across '
        f'all {summary["total_tests"]} accumulated tests. These joint-control samples are small '
        '(only 5–7 meets per group), so their uncertainty matters.', '',
        f'With breaststroke or butterfly separately as the adjustment reference, '
        f'{sum(r["adjusted_r"] > 0 for r in separate)}/8 estimates are positive and '
        f'{sum(r["holm_p_all_tests"] < .05 for r in separate)}/8 pass the same correction. '
        'These models have more complete observations, but control a less comprehensive performance proxy.', '',
        '**Interpretation:** the coefficients test whether freestyle and backstroke remain associated '
        'conditional on observed performance in other strokes, among swimmers who raced the required events. '
        'The result does not identify the correlation after removing all general or innate swimming ability.', '',
        '## Direct test and all sensitivity analyses', '',
        '| Course | Sex | Metric | Adjustment | Paired performances | Swimmers | Meets | Before, same sample | Adjusted r | Approx. 95% CI | Holm p |',
        '|---|---|---|---|---:|---:|---:|---:|---:|---|---:|',
    ]
    for r in results:
        lines.append(f'| {dict(Y="SCY", L="LCM")[r["course"]]} | {r["sex"]} | {r["metric"]} | '
                     f'{r["model"]} | {r["observations"]} | {r["distinct_identities"]} | {r["meets"]} | '
                     f'{r["unadjusted_same_sample_r"]:.3f} | {r["adjusted_r"]:.3f} | '
                     f'[{r["ci_low"]:.3f}, {r["ci_high"]:.3f}] | {r["holm_p_all_tests"]:.3g} |')
    lines += ['', '![Before and after adjustment](free_back_skill.png)', '',
        '## How skill is handled', '',
        '1. Use the fastest valid 100 per linked swimmer, meet and stroke. Require all model events '
        'at that meet and identical recorded race ages (8–19). Separate sex and course. '
        'Keep exact-age/meet peer groups with at least eight complete swimmers, following the original analysis.',
        '2. Rank all model strokes within these same complete peer groups, using average ranks for ties. '
        'Center and divide ranks by group size. Low ranks mean faster swimming in every stroke; '
        'reversing both tested scores to make higher mean better leaves the correlation unchanged.',
        '3. Regress freestyle rank on the other-stroke reference(s); regress backstroke rank on the same '
        'reference(s). Correlate the two residuals. Peer-group intercepts are absorbed by centering. '
        'The joint model controls separate breast and fly ranks, allowing their weights to differ. '
        'The mean-control sensitivity uses their equally weighted average on exactly the same four-event sample.',
        '4. Report unadjusted and adjusted coefficients on identical observations within each model. '
        'Single-reference models use larger three-event samples; they cannot be compared to the joint model '
        'as a pure effect of adding a control. The log-time joint sensitivity uses the identical four-event sample '
        'and subtracts each peer group’s mean log time in each stroke.', '',
        '**Exclude freestyle and backstroke from the skill proxy.** Averaging all four strokes would put '
        'the tested variables into their own control and mechanically constrain their residual relationship. '
        'The remaining strokes are imperfect indicators: measurement error can leave shared general skill '
        'in the residuals, and specialization can also influence them.', '',
        '## Complementary within-swimmer evidence', '',
        'The prior fixed-effects analysis subtracts each swimmer’s stroke-specific mean rank across '
        'repeated meets. This removes persistent additive rank advantages, answering whether departures '
        'from a swimmer’s usual rank covary. It is a different question from the conditional cross-sectional '
        'test above. Its free/back coefficients are:', '',
        '| Course | Sex | Repeated paired performances | Swimmers | Within-swimmer r |',
        '|---|---|---:|---:|---:|',
    ]
    for r in within:
        lines.append(f'| {dict(Y="SCY", L="LCM")[r["course"]]} | {r["sex"]} | '
                     f'{r["observations"]} | {r["distinct_identities"]} | {float(r["within_r"]):.3f} |')
    lines += ['', 'Changing form, fatigue, training, and opponent composition can still move both ranks '
        'together. Neither approach demonstrates that training freestyle causes better backstroke.', '',
        '## Inference, validation, and limits', '',
        'Approximate two-way swimmer/meet CR1 regression covariance, subtracting their intersection. '
        'Parameter count includes peer intercepts, control slopes and the freestyle slope. '
        'Student t degrees of freedom are the smaller cluster count minus one. Correlation intervals '
        'rescale slope intervals using observed residual variances, treating the ranks and that scale '
        'as fixed. They are conditional approximations, not full correlation-bootstrap intervals; '
        'with 5–7 meets in the joint models, inference is particularly fragile. Intervals are pointwise.', '',
        f'Holm correction includes the prior 76 tests and all {len(results)} new tests '
        f'({summary["total_tests"]} total), including all sensitivities. Tests are two-sided. '
        'The combined CSV updates corrections for historical tests without overwriting their original files. '
        'No formal before/after difference or uniquely strongest-stroke test is claimed.', '',
        'All computed partial coefficients are checked against the inverse correlation-matrix identity. '
        'Synthetic tests check removal of a measured shared skill signal, recovery of an additional '
        'free/back signal, and covariance against full peer-intercept regression. '
        'Frozen source hash is verified before reading; source data and old analyses are preserved.', '',
        'Complete-case selection favors swimmers entering multiple strokes; results do not necessarily '
        'generalize to specialists or all swimmers. Same-meet other-stroke performance may reflect '
        'fitness and fatigue as well as skill. Adjustment is descriptive, not an identified causal model. '
        'A stronger study would use reliable prior-season independent skill indicators and repeated '
        'absolute-time measurements, with explicit assumptions about the shared latent ability factor.', '',
        '### Joint-control sensitivity to individual meets', '',
        '| Course | Sex | Minimum r after omitting one meet | Maximum r after omitting one meet |',
        '|---|---|---:|---:|',
    ]
    for r in primary:
        lines.append(f'| {dict(Y="SCY", L="LCM")[r["course"]]} | {r["sex"]} | '
                     f'{r["leave_meet_out_r_min"]:.3f} | {r["leave_meet_out_r_max"]:.3f} |')
    lines += ['', 'These are descriptive stability checks, not additional significance tests.', '',
        '## Reproduce', '',
        '```bash',
        'python -m swimresearch.analysis.analyze_free_back_skill --analysis-dir output/illinois_snapshot_2026_10_02_213328',
        '.venv-chromix/bin/python -m unittest discover -s tests -p test_free_back_skill.py',
        '```', '', f'Source logical SHA-256: `{summary["source_sha256"]}`.', '',
        'Method references: [SAS partial correlation](https://support.sas.com/documentation/cdl/en/procstat/63104/HTML/default/procstat_corr_sect017.htm), '
        '[statsmodels two-way clustered covariance](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_cluster_2groups.html).', '',
    ]
    (out/'report.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-dir', type=Path, required=True)
    parent = parser.parse_args().analysis_dir.resolve()
    manifest = json.loads((parent/'manifest.json').read_text())
    source = Path(manifest['input'])
    if digest(source) != manifest['sha256']:
        raise ValueError('Frozen input hash changed')
    rows = load_hundreds(source)
    results = []
    for course in ('Y', 'L'):
        for sex in ('F', 'M'):
            for model, controls, average, metric in (
                ('breast_fly', ('breast', 'fly'), False, 'rank'),
                ('other_stroke_mean', ('breast', 'fly'), True, 'rank'),
                ('breast', ('breast',), False, 'rank'),
                ('fly', ('fly',), False, 'rank'),
                ('breast_fly', ('breast', 'fly'), False, 'log_time'),
            ):
                cells = matched_cells(rows, course, sex, controls, manifest['minimum_cell'])
                result = dict(analysis='free_back_other_stroke_adjusted', course=course, sex=sex,
                              stroke_a='free', stroke_b='back', model=model, metric=metric)
                result.update(estimate(cells, controls, metric, average))
                results.append(result)
    historical = list(csv.DictReader((parent/'stroke_extensions/combined_76_tests.csv').open()))
    within = [r for r in csv.DictReader((parent/'stroke_extensions/within_swimmer.csv').open())
              if (r['stroke_a'], r['stroke_b']) == ('free', 'back')]
    all_rows = historical + results
    adjusted = holm_adjust([float(r['p_two_sided']) for r in all_rows])
    combined = []
    for row, p in zip(all_rows, adjusted):
        if row in results:
            row['holm_p_all_tests'] = float(p)
        combined.append({k: row.get(k, '') for k in (
            'analysis', 'course', 'sex', 'stroke_a', 'stroke_b', 'model', 'metric', 'p_two_sided')}
                        | {'holm_p_all_tests': float(p)})
    out = parent/'free_back_skill'
    out.mkdir(exist_ok=True)
    write_csv(out/'results.csv', results)
    write_csv(out/'combined_tests.csv', combined)
    summary = dict(source_sha256=manifest['sha256'], analysis_date='2026-10-03',
                   new_tests=len(results), historical_tests=len(historical), total_tests=len(all_rows),
                   method='Free/back residual association conditional on other strokes; no target stroke in control',
                   source_input=str(source), minimum_peer_size=manifest['minimum_cell'],
                   positive=sum(r['adjusted_r'] > 0 for r in results),
                   significant_holm=sum(r['holm_p_all_tests'] < .05 for r in results))
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    plot_results(out, results)
    write_report(out, results, summary, within)
    print(json.dumps(summary, indent=2), flush=True)
    for r in results:
        print(json.dumps(r), flush=True)


if __name__ == '__main__':
    main()
