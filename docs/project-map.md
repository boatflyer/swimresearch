# Project map

| Location | What you’ll find |
| --- | --- |
| [`findings/`](../findings/README.md) | Final study report, slide deck, aggregate tables, and figures |
| [`swimresearch/analysis/`](../swimresearch/analysis/) | Seasonal and historical analyses, plus report generation |
| [`swimresearch/presentation/`](../swimresearch/presentation/) | Slide assembly and calculations used in the final presentation |
| [`swimresearch/`](../swimresearch/) | Shared storage, identity handling, and offline input preparation |
| [`tests/`](../tests/) | Offline analysis and storage tests |
| [`examples/`](../examples/) | Fictional inputs for the synthetic demo |
| `data/` and `output/` | Local research inputs and generated outputs |

## Main entry points

Run Python modules from the repository root.

| Task | Command |
| --- | --- |
| Analyze the synthetic ranked-stroke data | `python -m swimresearch.analysis.analyze_ranked_strokes --help` |
| Refit the primary seasonal freestyle and backstroke study | `python -m swimresearch.analysis.analyze_seasonal_free_back --help` |
| Rerun the historical six-pair analysis | `python -m swimresearch.analysis.analyze_stroke_skill --help` |
| Build the programmatic slide deck | `python -m swimresearch.presentation.build_research_presentation --help` |
| Reproduce the final slide’s Pearson and Spearman checks | `python -m swimresearch.presentation.analyze_presentation_spearman --help` |
| Run the offline tests | `python -m unittest discover -s tests` |

The primary analysis reads swimmer-level observations from the frozen Illinois
SQLite snapshot and writes the seasonal report and tables under the local
`output/` directory. The files in [`findings/`](../findings/README.md) are the
reviewed copies for sharing. The [reproduction guide](reproduction.md) lists the
inputs and flags for the empirical runs.
