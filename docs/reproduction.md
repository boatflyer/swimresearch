# Reproduce the research

Run commands from the repository root. The [synthetic demo](../README.md#run-the-synthetic-demo)
runs from a fresh clone. The frozen Illinois verification and historical reruns
below require local research inputs, manifests, and results excluded from Git.
In the original workspace, use the existing environments. Frozen verification
uses saved inputs and makes no network requests.

## Frozen source contract

The selected run is `output/illinois_snapshot_2026_10_02_213328/`. Its
`manifest.json` records the source input and logical table SHA-256:

```text
7687a01a58b85d3f8d1bc6d3465da67e06b9702c8ffca73b132b6abf4d781b46
```

The source has 574,711 rows. The logical input
`data/illinois_snapshot_2026_10_02_213328/times.csv` resolves to
`dataset.sqlite3 :: times` through `research_storage.py`; a missing physical
CSV does not mean the data is missing. Do not create a competing CSV to make
that path exist. The analysis rejects a logical hash mismatch.

## Verify existing seasonal results

This refits the models, all 400 bootstrap draws, and five prediction folds,
then compares the six numerical output files with saved results. It preserves
those numerical outputs and writes `seasonal_free_back/reproduction.json`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u -m swimresearch.analysis.analyze_seasonal_free_back --analysis-dir output/illinois_snapshot_2026_10_02_213328 --bootstrap 400 --folds 5 --seed 20261003 --verify
```

Success ends with `VERIFIED: all aggregate numerical outputs reproduce from
the frozen source.` It compares `results.csv`, `reliability.csv`,
`prediction_accuracy.csv`, `meet_calibration.csv`, `season_coverage.csv`, and
`narrow_comparison.csv` at relative tolerance `1e-10` and absolute tolerance
`1e-12`.

Run targeted tests without collection:

```bash
python -m unittest discover -s tests -p 'test_seasonal_free_back.py'
python -m unittest discover -s tests -p 'test_*skill.py'
```

The seasonal tests check season boundaries, cross-meet and single-indicator
eligibility, equal weighting, meet calibration, missing indicators, held-out
normalization, and exclusion of targets from indicator construction.

## Regenerate seasonal outputs and presentation

These commands overwrite generated files in their seasonal directories. Use
verification above to check existing numbers without replacing them. Preserve
a version before changing methods or parameters.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u -m swimresearch.analysis.analyze_seasonal_free_back --analysis-dir output/illinois_snapshot_2026_10_02_213328 --bootstrap 400 --folds 5 --seed 20261003
python -m swimresearch.presentation.build_research_presentation --analysis-dir output/illinois_snapshot_2026_10_02_213328 --seasonal
```

The analyzer writes its report/figures through `seasonal_free_back_report.py`.
This presentation command rebuilds the earlier programmatic deck with
`seasonal_research_presentation.py` and writes to
`seasonal_free_back/presentation/`. The [final presentation](../findings/README.md)
was developed from a separately edited deck using `enrich_user_presentation.py`.
Its input deck is stored in the original workspace.

## Historical six-pair and direct analyses

Historical commands regenerate their own outputs. They require the existing
baseline and `stroke_extensions/combined_76_tests.csv` to validate earlier
specifications and reconstruct the historical inference family.

```bash
python -m swimresearch.analysis.analyze_free_back_skill --analysis-dir output/illinois_snapshot_2026_10_02_213328
python -m swimresearch.analysis.analyze_stroke_skill --analysis-dir output/illinois_snapshot_2026_10_02_213328
python -m swimresearch.presentation.build_research_presentation --analysis-dir output/illinois_snapshot_2026_10_02_213328
```

Do not label those six-pair results seasonal; eligibility and metrics differ.
Do not change their historical multiplicity family to match a new study.

## Environments and dependencies

Install `requirements-analysis.txt` for the full analysis test suite. The
examples above assume an activated Python environment. Presentation builds
also require `python-pptx`, `reportlab`, and the system rendering tools
`pdftocairo` and `pdflatex`.

Earlier tracks whose source datasets were retired require restored private
inputs for exact reproduction. Their reports and study designs are described
in the [research guide](research.md).
