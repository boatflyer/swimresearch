"""Quantify cross-stroke agreement and extend the analysis to partial ranks.

Use the frozen input and the original 100 selection rules. Export aggregate
results only. Partial comparisons require all three strokes in the same peer
sample, and control linearly for within-group freestyle percentile rank.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, t

from swimresearch.analysis.analyze_expanded_significance import association, cluster_meat, stroke_cells
from swimresearch.analysis.analyze_200_evenness_significance import holm_adjust
from swimresearch.research_storage import open_table, digest as table_digest


def load_hundreds(path):
    selected = {}
    with open_table(path) as stream:
        for source in csv.DictReader(stream):
            if (source['distance'] != '100' or source['status'] != 'valid'
                    or source['course'] not in {'Y', 'L'}
                    or source['stroke'] not in {'free', 'back', 'breast', 'fly'}
                    or source['gender'] not in {'M', 'F'} or not source['age']):
                continue
            age, seconds = int(source['age']), float(source['time_seconds'])
            if not 8 <= age <= 19 or not math.isfinite(seconds) or seconds <= 0:
                continue
            row = {'swimmer': source['swimmer_id'], 'meet': source['meet_id'],
                   'year': int(source['meet_start_date'][:4]), 'age': age,
                   'sex': source['gender'], 'course': source['course'],
                   'stroke': source['stroke'], 'time': seconds,
                   'stable': source['identity_quality'] != 'meet_local'}
            key = (row['meet'], row['swimmer'], row['sex'], row['course'], row['stroke'])
            if key not in selected or seconds < selected[key]['time']:
                selected[key] = row
    return list(selected.values())


def coordinates(cells, fields=('x', 'y')):
    return [np.concatenate([(rankdata([r[f] for r in c])-(len(c)+1)/2)/len(c)
                            for c in cells]) for f in fields]


def triple_cells(rows, course, sex, a, b):
    people = defaultdict(dict)
    for row in rows:
        if row['course'] == course and row['sex'] == sex and row['stable']:
            people[(row['meet'], row['swimmer'])][row['stroke']] = row
    groups = defaultdict(list)
    for (meet, _), strokes in people.items():
        if not all(s in strokes for s in ('free', a, b)):
            continue
        free, first, second = (strokes[s] for s in ('free', a, b))
        if len({free['age'], first['age'], second['age']}) != 1:
            continue
        groups[(meet, free['age'])].append({**first, 'x': first['time'],
                                          'y': second['time'], 'z': free['time']})
    return [c for c in groups.values() if len(c) >= 8]


def partial_association(cells):
    x, y, z = coordinates(cells, ('x', 'y', 'z'))
    xr = x-z*(z@x)/(z@z)
    yr = y-z*(z@y)/(z@z)
    xx, yy, xy = float(xr@xr), float(yr@yr), float(xr@yr)
    r = xy/math.sqrt(xx*yy)
    # FWL for peer intercepts and the freestyle-rank covariate. Include the
    # covariate in the CR1 parameter count as well as the peer intercepts.
    score = xr*(yr-(xy/xx)*xr)
    people = [r['swimmer'] for c in cells for r in c]
    meets = [r['meet'] for c in cells for r in c]
    n, parameters = len(x), len(cells)+2
    mp, gp = cluster_meat(score, people, n, parameters)
    mm, gm = cluster_meat(score, meets, n, parameters)
    mb, _ = cluster_meat(score, list(zip(people, meets)), n, parameters)
    variance = (mp+mm-mb)/(xx*yy)
    if variance <= 0 or min(gp, gm) < 3:
        raise ValueError('Insufficient clusters/nonpositive partial covariance')
    se, df = math.sqrt(variance), min(gp, gm)-1
    half = float(t.ppf(.975, df))*se
    # Independently check the algebraic partial-correlation identity.
    corr = np.corrcoef([x, y, z])
    identity = (corr[0,1]-corr[0,2]*corr[1,2])/math.sqrt((1-corr[0,2]**2)*(1-corr[1,2]**2))
    np.testing.assert_allclose(r, identity, rtol=1e-12, atol=1e-12)
    # Verify FWL covariance against the full two-predictor normal equations.
    design = np.column_stack([x, z])
    inverse = np.linalg.inv(design.T@design)
    coeff = inverse@design.T@y
    residual = y-design@coeff
    score_full = design*residual[:,None]
    def matrix_meat(labels):
        sums = defaultdict(lambda: np.zeros(2))
        for val, label in zip(score_full, labels):
            sums[label] += val
        g = len(sums)
        return g/(g-1)*(n-1)/(n-parameters)*sum(np.outer(v,v) for v in sums.values())
    cov = inverse@(matrix_meat(people)+matrix_meat(meets)-matrix_meat(list(zip(people,meets))))@inverse
    np.testing.assert_allclose(variance, cov[0,0]*xx/yy, rtol=1e-10, atol=1e-14)
    return {'observations': n, 'distinct_identities': len(set(people)), 'meets': gm,
            'peer_groups': len(cells), 'unadjusted_same_sample_r': float(corr[0,1]),
            'partial_r': r, 'cluster_se': se, 'df': df,
            'ci_low': max(-1., r-half), 'ci_high': min(1., r+half),
            'p_two_sided': float(2*t.sf(abs(r/se), df)),
            'a_free_r': float(corr[0,2]), 'b_free_r': float(corr[1,2])}


def quarter_agreement(cells):
    x, y = coordinates(cells)
    a, b = x <= -.25, y <= -.25
    expected_joint = 0.
    for cell in cells:
        cx, cy = coordinates([cell])
        expected_joint += np.count_nonzero(cx <= -.25)*np.count_nonzero(cy <= -.25)/len(cell)
    rate = float(np.count_nonzero(a & b)/np.count_nonzero(a))
    baseline = float(expected_joint/np.count_nonzero(a))
    return {'observations': len(x), 'a_high_rank_count': int(a.sum()),
            'both_high_rank_count': int((a & b).sum()), 'conditional_rate': rate,
            'matched_independence_rate': baseline, 'rate_ratio': rate/baseline}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--analysis-dir', type=Path, required=True)
    parent = parser.parse_args().analysis_dir.resolve()
    manifest = json.loads((parent/'manifest.json').read_text())
    source = Path(manifest['input'])
    assert table_digest(source) == manifest['sha256'], 'Frozen input changed'
    rows = load_hundreds(source)
    original = list(csv.DictReader((parent/'significance.csv').open()))
    quarter = []
    for row in original:
        if row['analysis'] != '100_stroke':
            continue
        cells = stroke_cells(rows,row['course'],row['sex'],row['stroke_a'],row['stroke_b'],True,8)
        reconstructed = association(cells)
        for f in ('rank_r','ci_low','ci_high','p_two_sided'):
            np.testing.assert_allclose(reconstructed[f],float(row[f]),rtol=1e-10,atol=1e-90)
        quarter.append({k:row[k] for k in ('course','sex','stroke_a','stroke_b')}
                       | quarter_agreement(cells))
    partial = []
    for course in ('Y','L'):
        for sex in ('F','M'):
            for a,b in combinations(('back','breast','fly'),2):
                cells = triple_cells(rows,course,sex,a,b)
                partial.append({'course':course,'sex':sex,'stroke_a':a,'stroke_b':b}
                               | partial_association(cells))
    extended_ps = [float(r['p_two_sided']) for r in original]+[r['p_two_sided'] for r in partial]
    combined = holm_adjust(extended_ps)[len(original):]
    for row,p in zip(partial,combined):
        row['holm_p_all_52_tests'] = p
    output = parent/'stroke_extensions'
    output.mkdir(exist_ok=True)
    for name, data in [('quarter_agreement',quarter),('freestyle_adjusted',partial)]:
        with (output/f'{name}.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    summary={'source_logical_sha256':manifest['sha256'],
             'original_stroke_tests_reconstructed':len(quarter),
             'extension':'Partial correlation of within-peer centered percentile ranks, controlling linearly for freestyle rank; same three-stroke complete-case sample before and after adjustment.',
             'partial_tests':len(partial),'partial_positive':sum(r['partial_r']>0 for r in partial),
             'partial_significant_combined_52':sum(r['holm_p_all_52_tests']<.05 for r in partial),
             'quarter_definition':'Average-rank percentile <= 0.25, equivalently centered rank <= -0.25. Small groups and ties make the selected fraction differ slightly from 25%; chance baseline preserves actual peer-group marginals.',
             'quarter_inference':'Descriptive observed conditional proportions; not out-of-sample prediction or a prospective classifier.',
             'partial_inference':'Approximate two-way swimmer/meet CR1 regression interval conditional on observed ranks and controls. CR1 counts peer intercepts plus two slopes. All new p-values corrected with the original 40 tests (52 total).',
             'validation':'All 24 original stroke estimates and inference reconstructed; each partial coefficient checked against the three-correlation identity, and FWL covariance checked against full multivariable normal-equation covariance.',
             'limitation':'Freestyle rank is a measured performance proxy, not an identified general-ability factor. Removing its linear association does not isolate stroke mechanics, establish a causal effect, or measure improvement.'}
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    for row in quarter:
        if row['stroke_a']=='free' and row['stroke_b']=='back':print('AGREEMENT',json.dumps(row))
    for row in partial:print('PARTIAL',json.dumps(row))


if __name__ == '__main__':
    main()
