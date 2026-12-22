"""Reconstruct slide calculations from the official analysis; export ranks only."""
import csv
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from swimresearch.analysis.analyze_expanded_significance import (
    load_selected, stroke_cells, evenness_cells, association,
)

from swimresearch.research_storage import ROOT
OUT = ROOT / 'output/illinois_official_rerun_2026_10_01/presentation/calculations'


def rank_coordinates(cells):
    xs, ys = [], []
    for cell in cells:
        n = len(cell)
        xs.extend((rankdata([r['x'] for r in cell]) - (n+1)/2)/n)
        ys.extend((rankdata([r['y'] for r in cell]) - (n+1)/2)/n)
    return np.array(xs), np.array(ys)


def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--analysis-dir',type=Path,default=OUT.parent.parent)
    args=parser.parse_args()
    OUT=args.analysis_dir.resolve()/'presentation/calculations'
    OUT.parent.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    official = OUT.parent.parent
    manifest = json.loads((official/'manifest.json').read_text())
    hundreds, twohundreds, audit, digest = load_selected(Path(manifest['input']))
    if digest != manifest['sha256']:
        raise ValueError('Official data changed: rerun the research analysis before rebuilding these figures.')
    results = list(csv.DictReader((official/'significance.csv').open()))
    for row in results:
        cells = (stroke_cells(hundreds,row['course'],row['sex'],row['stroke_a'],row['stroke_b'],True,8)
                 if row['analysis']=='100_stroke'
                 else evenness_cells(twohundreds,row['course'],row['stroke_a'],row['metric'],True,8))
        actual = association(cells)
        for field in ['rank_r','cluster_se','ci_low','ci_high','p_two_sided']:
            assert np.isclose(actual[field],float(row[field]),rtol=1e-10,atol=1e-90), (field,row)
        assert actual['observations']==int(row['observations'])
    arrays = {}
    summary = {'source_logical_sha256':digest,'all_primary_tests_reconstructed':len(results),
               'export':'Centered rank coordinates only; no names, identities, meet dates, or raw individual times.'}
    for name,cells in [
        ('stroke',stroke_cells(hundreds,'Y','F','free','back',True,8)),
        ('pacing',evenness_cells(twohundreds,'Y','free','last_three',True,8)),
    ]:
        x,y=rank_coordinates(cells)
        arrays[name+'_x']=x;arrays[name+'_y']=y
        xx=float(x@x);yy=float(y@y);xy=float(x@y)
        summary[name]={'observations':len(x),'peer_groups':len(cells),
                       'sum_x_squared':xx,'sum_y_squared':yy,'sum_xy':xy,
                       'rank_r':xy/np.sqrt(xx*yy),
                       'definition':'Female SCY 100 free/back' if name=='stroke' else 'SCY 200 free, later-three split CV; sex-specific peer groups pooled'}
    free=[60,62,64,66,68,70,72,74]
    back=[70,74,72,78,76,82,80,84]
    rx=rankdata(free);ry=rankdata(back)
    x=(rx-4.5)/8;y=(ry-4.5)/8
    summary['worked_stroke']={'label':'Invented example, eight swimmers in one eligible peer group',
        'free_times':free,'back_times':back,'free_ranks':rx.tolist(),'back_ranks':ry.tolist(),
        'x':x.tolist(),'y':y.tolist(),'sum_xy':float(x@y),'sum_x_squared':float(x@x),
        'sum_y_squared':float(y@y),'r':float(x@y/np.sqrt((x@x)*(y@y)))}
    profiles={'steady_later':[25,30,30,30],'variable_later':[25,27,30,33]}
    summary['worked_pacing']={}
    for label,times in profiles.items():
        summary['worked_pacing'][label]={'splits':times,'cumulative':np.cumsum(times).tolist(),
            'finish':sum(times),'later_mean':float(np.mean(times[1:])),
            'later_sd':float(np.std(times[1:])),
            'all_cv_percent':float(np.std(times)/np.mean(times)*100),
            'later_cv_percent':float(np.std(times[1:])/np.mean(times[1:])*100)}
    np.savez_compressed(OUT/'rank_coordinates.npz',**arrays)
    (OUT/'calculation_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if not k.startswith('worked_')},indent=2))


if __name__=='__main__':main()
