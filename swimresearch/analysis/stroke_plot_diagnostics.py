"""Audit rank-density geometry against exact within-peer-group independence.

The expected histogram is analytic, not a significance test: each possible
within-group pairing has probability 1/n under a random permutation. Export
anonymous coordinates, group boundaries, and aggregated diagnostics only.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from swimresearch.analysis.analyze_expanded_significance import load_selected, stroke_cells


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--analysis-dir', type=Path, required=True)
    output = parser.parse_args().analysis_dir.resolve()
    manifest = json.loads((output / 'manifest.json').read_text())
    hundreds, _, _, digest = load_selected(Path(manifest['input']))
    assert digest == manifest['sha256'], 'Frozen input changed'
    cells = stroke_cells(hundreds, 'Y', 'F', 'free', 'back', True, 8)
    coords = np.load(output / 'presentation/calculations/rank_coordinates.npz')
    arrays, expected = [], np.zeros((28, 28))
    totals = dict.fromkeys(('same_rank', 'opposite_rank', 'x_zero', 'y_zero'), 0)
    null = dict.fromkeys(('same_rank', 'opposite_rank'), 0.)
    edges = np.linspace(-.5, .5, 29)
    for cell in cells:
        n = len(cell)
        x = (rankdata([r['x'] for r in cell]) - (n + 1)/2)/n
        y = (rankdata([r['y'] for r in cell]) - (n + 1)/2)/n
        arrays.append((x, y))
        # Histogram expectation under independent permutations within this cell.
        expected += np.outer(np.histogram(x, edges)[0], np.histogram(y, edges)[0])/n
        totals['same_rank'] += int(np.isclose(x, y, rtol=0, atol=1e-12).sum())
        totals['opposite_rank'] += int(np.isclose(x, -y, rtol=0, atol=1e-12).sum())
        totals['x_zero'] += int((x == 0).sum())
        totals['y_zero'] += int((y == 0).sum())
        null['same_rank'] += np.isclose(x[:, None], y[None, :], rtol=0, atol=1e-12).sum()/n
        null['opposite_rank'] += np.isclose(x[:, None], -y[None, :], rtol=0, atol=1e-12).sum()/n
    x, y = (np.concatenate([a[i] for a in arrays]) for i in (0, 1))
    np.testing.assert_allclose(x, coords['stroke_x'], rtol=0, atol=0)
    np.testing.assert_allclose(y, coords['stroke_y'], rtol=0, atol=0)
    actual = np.histogram2d(x, y, bins=edges)[0]
    np.testing.assert_allclose(actual.sum(0), expected.sum(0), atol=1e-10)
    np.testing.assert_allclose(actual.sum(1), expected.sum(1), atol=1e-10)
    # Independent pairing in each centered cell has exactly zero cross-product.
    null_xy = sum(a.sum()*b.sum()/len(a) for a, b in arrays)
    assert abs(null_xy) < 1e-12
    result = {
        'source_logical_sha256': digest, 'observations': len(x),
        'peer_groups': len(cells), 'group_size_counts': dict(sorted(Counter(map(len, cells)).items())),
        'odd_sized_groups': sum(len(c) % 2 for c in cells),
        'observed_exact_lines': totals, 'expected_exact_lines_under_independence': null,
        'observed_rank_r': float(x@y/np.sqrt((x@x)*(y@y))),
        'null_expected_cross_product': float(null_xy),
        'observed_diagonal_to_null_ratio': float(totals['same_rank']/null['same_rank']),
        'observed_antidiagonal_to_null_ratio': float(totals['opposite_rank']/null['opposite_rank']),
        'method': 'Sum outer products of per-cell marginal bin counts divided by cell size; exact expectation over all random within-cell permutations. Same bin edges as the displayed observation plot.',
        'interpretation': 'Rank grids have matching and reflected positions, so diagonals can have regular structure even under independence. Compare observed density with the null expectation. Excess along the positive diagonal is the association; axes also reflect midpoint ranks and drawn guides. This diagnostic does not replace clustered inference.',
    }
    folder = output / 'presentation/calculations'
    np.savez_compressed(folder / 'stroke_density_diagnostics.npz', observed=actual,
                        expected=expected, edges=edges, group_sizes=np.array(list(map(len, cells))))
    (folder / 'stroke_density_audit.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
