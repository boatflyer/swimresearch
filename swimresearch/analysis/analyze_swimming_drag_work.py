"""Exploratory constant-drag model; this does not estimate metabolic energy.

Model: F=k*v^2, P=k*v^3, W=sum(k*d_i*(d_i/t_i)^2).
Relative work compares a split profile to uniform speed over the same distance
in the same time. k cancels. Starts, turns, and within-length speed are unresolved.
"""
from __future__ import annotations

import csv
import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np

from swimresearch.analysis.analyze_200_split_ratios import validated_200_quarters

from swimresearch.research_storage import ROOT
OUT = ROOT / 'output/illinois_official_rerun_2026_10_01'


def drag_work(split_seconds, split_meters, k):
    """Mechanical joules against modeled drag, with k in N/(m/s)^2."""
    values = tuple(float(x) for x in split_seconds)
    if not values or any(not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError('Split times must be positive and finite')
    if not math.isfinite(split_meters) or split_meters <= 0 or not math.isfinite(k) or k < 0:
        raise ValueError('Distance must be positive; k must be nonnegative and finite')
    return k * math.fsum(split_meters * (split_meters / seconds)**2 for seconds in values)


def relative_work(split_seconds):
    """Work / uniform-speed work; same total time and equal segment distances."""
    values = tuple(float(x) for x in split_seconds)
    if not values or any(not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError('Split times must be positive and finite')
    mean = math.fsum(values) / len(values)
    return math.fsum((mean / seconds)**2 for seconds in values) / len(values)


def main():
    dbpath = ROOT / 'data/illinois_five_year/dataset.sqlite3'
    selected = {}
    with sqlite3.connect(f'{dbpath.as_uri()}?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        for source in db.execute("SELECT swimmer_id, meet_id, course, distance, stroke, gender, age, time_seconds, split_times_seconds, split_conflict, round FROM times WHERE distance='200' AND course IN ('Y','L') AND stroke IN ('free','back','breast','fly') AND gender IN ('F','M') AND CAST(age AS INTEGER) BETWEEN 8 AND 19 AND identity_quality != 'meet_local' AND split_times_seconds != ''"):
            row = dict(source)
            if row['split_conflict'].lower() == 'true':
                continue
            quarters = validated_200_quarters(row)
            if quarters is None or [s['distance'] for s in json.loads(row['split_times_seconds'])] != [50,100,150,200]:
                continue
            key=(row['meet_id'],row['swimmer_id'],row['gender'],row['course'],row['stroke'])
            priority=(row['round'] != 'prelim',float(row['time_seconds']))
            if key not in selected or priority < selected[key][0]:
                selected[key]=(priority,{**row,'quarters':quarters})
    cells=defaultdict(list)
    for _,row in selected.values():
        cells[(row['meet_id'],row['course'],row['stroke'],row['gender'],int(row['age']))].append(row)
    grouped=defaultdict(list)
    for cell in cells.values():
        if len(cell)<8:
            continue
        grouped[(cell[0]['course'],cell[0]['stroke'])].extend(cell)
    summary=[]
    for (course,stroke),rows in sorted(grouped.items()):
        for metric in ('all_four','last_three'):
            values=np.array([100*(relative_work(r['quarters'] if metric=='all_four' else r['quarters'][1:])-1) for r in rows])
            summary.append({'course':course,'stroke':stroke,'metric':metric,
                            'swimmer_event_observations':len(rows),
                            'median_model_excess_work_percent':float(np.median(values)),
                            'p25_model_excess_work_percent':float(np.quantile(values,.25)),
                            'p75_model_excess_work_percent':float(np.quantile(values,.75))})
    with (OUT/'drag_work_model.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    later=[r for rs in grouped.values() for r in rs]
    manifest={'scope':'Same stable-identity peer cells as the main evenness analysis; descriptive model only',
              'observations':len(later),'median_later_split_model_excess_percent':float(np.median([100*(relative_work(r['quarters'][1:])-1) for r in later])),
              'formula':'W_drag = k * sum(d_i * (d_i/t_i)^2); R = mean((mean(t_i)/t_i)^2)',
              'calorie_estimate':False,'absolute_k_calibrated':False,
              'assumptions':['Quadratic drag with constant effective k within each comparison','Constant speed inside each 50 segment','Same distance and same total time for the uniform-speed reference','Start and turn work, added mass, acceleration, stroke-cycle variation, and metabolic efficiency are not measured'],
              'warning':'A deterministic transformation of the split profile is not independent evidence that energy causes the observed performance association.'}
    (OUT/'drag_work_model_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    notes='''# A rough energy model from split times

Times allow a **drag-work model**, not a measured estimate of total energy use.

At a constant velocity, 1/2 m v² is the swimmer's kinetic energy. Continued swimming dissipates mechanical energy against water resistance. With quadratic drag F = k v², required drag power is P = F v = k v³. Summing that power across each segment gives W_drag = k Σ d_i (d_i/t_i)². Distances must be in meters for joules; a 50-yard segment is 45.72 m.

For equal-distance splits, comparing the observed profile against uniform speed over the same distance in the same time gives R = mean[(mean(t_i)/t_i)²]. The unknown k cancels. R−1 is the extra modeled mechanical drag work associated with the split profile. Constant split times minimize this work under these assumptions. This follows from convexity and is built into the model; it is not a new empirical finding.

**Illustration only:** a 60 kg swimmer averaging 2 m/s has about 0.1 kJ of kinetic energy. If we assume k = 30 N/(m/s)², swimming 200 m at that speed requires about 25 kJ of modeled drag work. These are assumed inputs, not parameters measured in the Illinois records. Doubling k doubles the joule estimate. To turn drag work into calories, one would need appropriate measured efficiency and other mechanical/metabolic costs. No calorie estimate is reported here.

The same calculation can compare steadier and more variable split profiles without choosing k. The aggregate CSV applies this model to the same selected races and peer cells as the existing evenness analysis. Its percentiles describe modeled profile costs, not uncertainty intervals or individual energy measurements. The primary later-split comparison excludes the dive-affected first 50, although every 50 still includes starts/turns and unobserved speed fluctuations. The model averages those away and does not estimate their energetic cost. The slowest versus fastest split comparison cannot establish who used more metabolic energy.

Sources:

- [Toussaint, Roos & Kolmogorov (2004), The determination of drag in front crawl swimming](https://pubmed.ncbi.nlm.nih.gov/15388307/): quadratic drag is a modeling assumption, and different drag measurement methods disagree.
- [Gatta, Cortesi & Zamparo (2016), Power generated by thrust and power to overcome drag](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0162387): drag power equals drag force times speed; coefficients depend on swimmer and conditions.
- [Zamparo et al. (2005), An energy balance of front crawl](https://pubmed.ncbi.nlm.nih.gov/15702343/): total mechanical/metabolic work includes components beyond body drag.

Reproduce: `python -m swimresearch.analysis.analyze_swimming_drag_work`.
'''
    (OUT/'drag_work_model.md').write_text(notes)
    print(json.dumps(manifest,indent=2))
    for row in summary:
        if row['metric']=='last_three':print(row['course'],row['stroke'],row['median_model_excess_work_percent'])


if __name__ == '__main__':
    main()
