"""Within-swimmer rank association on the frozen paired 100 data.

Remove each swimmer's stroke-specific mean rank across eligible meets. This
controls additive, persistent differences in rank; it is not a causal estimate
or a model of absolute time improvement. Export aggregates only.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import t
from scipy import sparse
from scipy.sparse.linalg import lsqr
from swimresearch.analysis.extend_stroke_correlations import load_hundreds, coordinates
from swimresearch.analysis.analyze_expanded_significance import stroke_cells, cluster_meat
from swimresearch.analysis.analyze_200_evenness_significance import holm_adjust
from swimresearch.research_storage import digest


def demean(values, groups):
    counts = np.bincount(groups)
    return values - (np.bincount(groups, weights=values)/counts)[groups]


def estimate(cells):
    x, y = coordinates(cells)
    people = np.array([r['swimmer'] for c in cells for r in c])
    meets = np.array([r['meet'] for c in cells for r in c])
    counts = Counter(people)
    keep = np.array([counts[p] >= 2 for p in people])
    x, y, people, meets = (v[keep] for v in (x, y, people, meets))
    _, groups = np.unique(people, return_inverse=True)
    n, swimmers = len(x), len(set(people))
    xr, yr = demean(x, groups), demean(y, groups)
    xx, yy, xy = xr@xr, yr@yr, xr@yr
    beta = xy/xx
    r = xy/np.sqrt(xx*yy)
    score = xr*(yr-beta*xr)
    k = swimmers + 1  # swimmer intercepts plus slope, ranks treated as observed
    mp, gp = cluster_meat(score, people, n, k)
    mm, gm = cluster_meat(score, meets, n, k)
    mb, _ = cluster_meat(score, list(zip(people, meets)), n, k)
    variance = (mp+mm-mb)/(xx*yy)
    if variance <= 0 or min(gp,gm)<3:
        raise ValueError('Nonpositive covariance or insufficient clusters')
    se, df = np.sqrt(variance), min(gp,gm)-1
    half = t.ppf(.975,df)*se
    # Verify the within estimator against a full swimmer-dummy regression.
    dummy = sparse.csr_matrix((np.ones(n),(np.arange(n),groups)),shape=(n,swimmers))
    design = sparse.hstack([sparse.csr_matrix(x[:,None]), dummy],format='csr')
    fit = lsqr(design,y,atol=1e-12,btol=1e-12)
    np.testing.assert_allclose(fit[0][0],beta,rtol=1e-9,atol=1e-10)
    np.testing.assert_allclose(y-design@fit[0],yr-beta*xr,atol=1e-9)
    # Any arbitrary constant added to either stroke for each swimmer disappears.
    offset = np.sin(np.arange(swimmers))
    np.testing.assert_allclose(demean(x+offset[groups],groups),xr,atol=1e-14)
    np.testing.assert_allclose(demean(y-2*offset[groups],groups),yr,atol=1e-14)
    np.testing.assert_allclose(np.bincount(groups,weights=xr),0,atol=1e-14)
    return dict(observations=n,distinct_identities=swimmers,meets=gm,
                original_observations=len(keep),single_appearance_observations=int((~keep).sum()),
                repeated_sample_r=float(np.corrcoef(x,y)[0,1]),within_r=float(r),
                cluster_se=float(se),df=df,ci_low=float(max(-1,r-half)),ci_high=float(min(1,r+half)),
                p_two_sided=float(2*t.sf(abs(r/se),df)),
                freestyle_or_first_rank_within_variance_fraction=float(xx/np.sum((x-x.mean())**2)),
                second_rank_within_variance_fraction=float(yy/np.sum((y-y.mean())**2)))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--analysis-dir',type=Path,required=True)
    parent=parser.parse_args().analysis_dir.resolve()
    manifest=json.loads((parent/'manifest.json').read_text())
    assert digest(Path(manifest['input']))==manifest['sha256']
    rows=load_hundreds(Path(manifest['input']))
    original=list(csv.DictReader((parent/'significance.csv').open()))
    partial=list(csv.DictReader((parent/'stroke_extensions/freestyle_adjusted.csv').open()))
    results=[]
    for row in original:
        if row['analysis']!='100_stroke':continue
        cells=stroke_cells(rows,row['course'],row['sex'],row['stroke_a'],row['stroke_b'],True,8)
        result={k:row[k] for k in ('course','sex','stroke_a','stroke_b')}
        result.update(estimate(cells));results.append(result)
    all_rows=original+partial+results
    adjusted=holm_adjust([float(r['p_two_sided']) for r in all_rows])
    family=[]
    for i,(row,p) in enumerate(zip(all_rows,adjusted)):
        family.append({'analysis':row.get('analysis','freestyle_adjusted' if i<52 else 'within_swimmer'),
                       **{k:row[k] for k in ('course','sex','stroke_a','stroke_b')},
                       'p_two_sided':row['p_two_sided'],'holm_p_all_76_tests':p})
        if i>=52:row['holm_p_all_76_tests']=p
    out=parent/'stroke_extensions'
    for name,data in [('within_swimmer',results),('combined_76_tests',family)]:
        with (out/f'{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    summary={'source_sha256':manifest['sha256'],'tests':len(results),
             'significant_holm_76':sum(r['holm_p_all_76_tests']<.05 for r in results),
             'positive':sum(r['within_r']>0 for r in results),
             'partial_significant_holm_76':sum(float(r['holm_p_all_76_tests'])<.05 for r in family[40:52]),
             'method':'Pearson correlation of original peer-centered ranks after subtracting each swimmer\'s stroke-specific mean across eligible meets. Restrict to swimmers observed in both strokes at two or more meets. Original peer ranks are retained, not re-ranked among repeaters. Before/after uses exactly the same repeat-swimmer subset.',
             'inference':'Approximate two-way swimmer/meet clustered CR1 regression inference conditional on observed ranks. Parameter count = swimmer intercepts + one slope. t degrees of freedom = min(swimmers,meets)-1. Intervals are not simultaneous. Holm includes original 40, prior 12 partial, and all 24 new within-swimmer tests (76).',
             'validation':'All 24 within slopes and residuals match sparse full swimmer-dummy regressions; arbitrary swimmer-specific offsets leave residuals unchanged.',
             'limits':'Removes additive stable differences in rank, not all innate ability or changing fitness/training/fatigue. Different opponent fields can move both ranks together. Meets are not chronological differences; this does not establish improvement, training transfer, or causation. Complete-case repeated participation is selected.'}
    (out/'within_swimmer_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    for r in results:print(json.dumps(r))

if __name__=='__main__':main()
