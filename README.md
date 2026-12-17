# Swimming research

This project analyzes swimming results.
The current primary study asks whether seasonal 100 freestyle predicts
100 backstroke after adjusting for observed breaststroke/butterfly performance.
The repository contains offline analysis, presentation code, tests, and a
synthetic demo. Empirical inputs and generated research artifacts are stored locally.

## Run the synthetic demo

From the repository root, use Python 3.11 or newer:

```bash
python3 -m venv .venv
. .venv/bin/activate
python examples/make_demo.py
python analyze_ranked_strokes.py --rankings data/demo/rankings.csv --times data/demo/times.csv --output output/demo
```

The demo runs offline. Its fictional inputs live in `data/demo/dataset.sqlite3`,
which the analyzer reads through the `.csv` table names above. The report
and analysis tables appear in `output/demo/`.

## Start here

| Need | Read |
|---|---|
| Current question, limitations, and historical studies | [Research guide](docs/research.md) |
| Verify frozen results or rebuild the presentation | [Reproduction commands](docs/reproduction.md) |
| Locate analyses, inputs, and outputs | [Project map](docs/project-map.md) |

## Current results

The seasonal freestyle–backstroke study includes 67,818 supporting races and
11,839 swimmer-seasons, analyzed separately by sex and course. Ordinary valid races can occur at different
meets in the same predefined September–August season. At least one independent
skill indicator is required. The study uses ordinary race times.

Adjusted seasonal correlations are approximately .58–.61, or .45–.49 when both
skill indicators are observed. These predictive associations are conditional
on the observed skill indicators. See the [research guide](docs/research.md)
for study design and limitations.

In the original research workspace, the report, figures, and presentation are
under `output/illinois_snapshot_2026_10_02_213328/seasonal_free_back/`. The
historical six-pair report is in the adjacent `stroke_skill/` directory and
uses the narrower same-meet design.

## Local inputs

The empirical analyses require the local frozen data and manifests described in
the [reproduction guide](docs/reproduction.md). The original workspace keeps
source acquisition tools, browser files, and private data locally.
