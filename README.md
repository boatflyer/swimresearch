# Swimming research

This project analyzes swimming results.
The current primary study asks whether seasonal 100 freestyle predicts
100 backstroke after adjusting for observed breaststroke/butterfly performance.
The repository contains offline analysis, presentation code, tests, and a
synthetic demo. Empirical inputs and generated research artifacts are stored locally.

## Final findings

| Read | What it contains |
| --- | --- |
| [Seasonal study report](findings/report.md) | Full methods, results, figures, and limitations |
| [Final slides (PDF)](findings/swimming_research.pdf) · [PowerPoint](findings/swimming_research.pptx) | The nine-slide presentation used to share the study |
| [Aggregate tables and estimates](findings/README.md) | Matching rules, prediction accuracy, and the final correlation estimates |

## Code and reproduction

[Analysis code](swimresearch/analysis/) · [Presentation code](swimresearch/presentation/) · [Research guide](docs/research.md) · [Reproduction guide](docs/reproduction.md) · [Project map](docs/project-map.md)

## Run the synthetic demo

From the repository root, use Python 3.11 or newer:

```bash
python3 -m venv .venv
. .venv/bin/activate
python examples/make_demo.py
python -m swimresearch.analysis.analyze_ranked_strokes --rankings data/demo/rankings.csv --times data/demo/times.csv --output output/demo
```

The demo runs offline. Its fictional inputs live in `data/demo/dataset.sqlite3`,
which the analyzer reads through the `.csv` table names above. The report
and analysis tables appear in `output/demo/`.

## Current results

The seasonal freestyle–backstroke study includes 67,818 supporting races and
11,839 swimmer-seasons, analyzed separately by sex and course. Valid races can
occur at different meets in the same predefined September–August season. The
study uses ordinary race times and requires at least one independent skill
indicator.

Adjusted seasonal correlations are approximately .58–.61, or .45–.49 when both
skill indicators are observed. These predictive associations are conditional
on the observed skill indicators. See the [research guide](docs/research.md)
for study design and limitations.

The historical six-pair report uses the narrower same-meet design and is
archived in the original research workspace.

## Local inputs

The empirical analyses require the local frozen data and manifests described in
the [reproduction guide](docs/reproduction.md). The original workspace keeps
source acquisition tools, browser files, and private data locally.
