"""Verify presentation evidence and export aggregate plot bins, never identities.

Uses the immutable logical input through research_storage. Does not regenerate
the study's CSVs, report, bootstrap intervals, or live collection state.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from swimresearch.analysis.analyze_seasonal_free_back import (
    STRATA, SeasonData, control_design, cross_validate, masks,
    point_estimates, select_races, weighted_residual,
)
from swimresearch.analysis.analyze_seasonal_extensions import run_e1_cohort_decomposition
from swimresearch.research_storage import digest


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def compare(saved, fresh):
    for field, value in fresh.items():
        if isinstance(value, (int, float)):
            np.testing.assert_allclose(float(saved[field]), value, rtol=1e-10, atol=1e-12,
                                       err_msg=field)
        else:
            assert saved[field] == str(value), (field, saved[field], value)


def build_evidence(parent):
    study = parent / 'seasonal_free_back'
    output = study / 'presentation' / 'calculations'
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((parent / 'manifest.json').read_text())
    summary = json.loads((study / 'summary.json').read_text())
    source = Path(manifest['input'])
    source_hash = digest(source)
    assert source_hash == manifest['sha256'] == summary['source_sha256']
    races, audit = select_races(source)
    original = read(study / 'results.csv')
    decomposition = read(study / 'cohort_decomposition.csv')
    accuracy = read(study / 'prediction_accuracy.csv')
    checks = []
    for index, (course, sex) in enumerate(STRATA):
        print(f'Verifying {course}/{sex}: point estimates, same-cohort comparisons, held-out prediction', flush=True)
        data = SeasonData([r for r in races if (r['course'], r['sex']) == (course, sex)])
        fresh, values, _, _ = point_estimates(data)
        for result in fresh:
            saved = next(r for r in original if (r['course'], r['sex'], r['rule']) ==
                         (course, sex, result['rule']))
            compare(saved, result)
        for result in run_e1_cohort_decomposition(data, values, masks(data)):
            saved = next(r for r in decomposition if
                         (r['course'], r['sex'], r['cohort'], r['specification']) ==
                         (course, sex, result['cohort'], result['specification']))
            compare(saved, result)
        for result in cross_validate(data, summary['cv_folds'], summary['seed'] + index):
            saved = next(r for r in accuracy if (r['course'], r['sex'], r['group']) ==
                         (course, sex, result['group']))
            compare(saved, result)
        checks.append({'course': course, 'sex': sex, 'point_rules_verified': len(fresh),
                       'same_cohort_specifications_verified': 6, 'prediction_groups_verified': 3})
        if (course, sex) == ('Y', 'F'):
            units = np.flatnonzero(masks(data)['season_both_indicators'])
            nuisance, controls = control_design(data, units, 3)
            panels = []
            # Identical swimmers, weights, scale and binning in both panels.
            edges = np.linspace(-.20, .20, 33)
            stats = []
            for adjust in (False, True):
                design = np.column_stack([nuisance, values[units][:, controls]]) if adjust else nuisance
                x, _ = weighted_residual(values[units, 0], design, np.ones(len(units)))
                y, _ = weighted_residual(values[units, 1], design, np.ones(len(units)))
                counts, _, _ = np.histogram2d(x, y, bins=(edges, edges))
                panels.append(counts)
                stats.append({'adjust_other_strokes': adjust, 'swimmer_seasons': len(units),
                              'r': float(np.corrcoef(x, y)[0, 1]),
                              'outside_display': int(len(units) - counts.sum())})
            np.savez_compressed(output / 'same_swimmers_density.npz', edges=edges,
                                before=panels[0], after=panels[1])
            (output / 'same_swimmers_density.json').write_text(json.dumps(stats, indent=2) + '\n')

    files = ['results.csv', 'cohort_decomposition.csv', 'prediction_accuracy.csv',
             'summary.json', 'reproduction.json']
    record = {
        'source_sha256': source_hash, 'source_rows': audit['source_rows'],
        'checks': checks, 'prediction_folds': summary['cv_folds'],
        'prediction_seed': summary['seed'],
        'input_files_sha256': {f: hashlib.sha256((study / f).read_bytes()).hexdigest() for f in files},
        'bootstrap_intervals': 'Read from saved results.csv; existing 400-draw verification in reproduction.json. Not refitted here.',
        'density': 'Aggregate bin counts only; same Girls SCY both-indicator cohort, equal swimmer-season weights.',
        'excluded_claims': {
            'prospective_prediction.csv': 'Extension fits and scores the same observations and normalizes using the full dataset; not held-out future prediction.',
            'four_stroke_tetrads.csv': 'Descriptive correlation products cannot prove a single biological cause or that remaining association is entirely an artifact.',
            'subgroup_stability.csv': 'Cross-sectional age comparisons do not establish individual specialization or its cause.'
        }
    }
    (output / 'evidence_verification.json').write_text(json.dumps(record, indent=2) + '\n')
    print('VERIFIED presentation evidence; original scientific outputs preserved.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-dir', type=Path, required=True)
    build_evidence(parser.parse_args().analysis_dir.resolve())
