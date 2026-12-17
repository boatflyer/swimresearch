# Project map

Root Python locations preserve compatibility. Many scripts derive their root
from `__file__`, import sibling modules, or launch root-relative subprocesses.
Those locations determine the default input and output paths.

## Directory roles

| Location | Role | Maintenance rule |
|---|---|---|
| Root `*.py` | Analysis, local data preparation, and presentation entry points | Preserve the root-relative paths |
| `tests/` | Offline research and storage tests | Run with `python -m unittest discover -s tests` |
| `examples/` | Synthetic demo | Generates fictional local inputs |
| `docs/` | Study designs and reproduction instructions | Start at the root README |
| `data/` | Local research inputs and frozen snapshots | Stored outside Git |
| `output/` | Local reports, figures, and presentation exports | Stored outside Git |

## Main source modules

| Task | Modules |
|---|---|
| Seasonal free/back | `analyze_seasonal_free_back.py`, `seasonal_free_back_report.py` |
| Current presentation | `build_research_presentation.py --seasonal`, `seasonal_research_presentation.py` |
| Historical six-pair adjustment | `analyze_stroke_skill.py` |
| Earlier direct adjustment/extensions | `analyze_free_back_skill.py`, `extend_stroke_correlations.py`, `adjust_stroke_swimmer_effects.py`, `stroke_plot_diagnostics.py` |
| Baseline/presentation | `analyze_expanded_significance.py`, `research_presentation_content.py`, `presentation_calculations.py` |
| Logical CSV/SQLite abstraction | `research_storage.py`; report CSVs stay ordinary files |
| Frozen merge/snapshot | `prepare_swimcloud_analysis.py` |
| Other cohorts | `analyze_usms.py`, `analyze_lenex_youth.py`, `analyze_world_aquatics.py`, `analyze_illinois_championships.py` |
| Longitudinal/pacing | `analyze_illinois_longitudinal.py`, `analyze_adjusted_improvement.py`, `analyze_stroke_trends.py`, `analyze_illinois_pacing.py`, `analyze_200_*`, `analyze_long_distance_pacing.py` |

## Current data-to-result chain

```text
official normalized sources + committed scraper snapshot
  -> frozen data/illinois_snapshot_2026_10_02_213328/dataset.sqlite3 :: times
  -> output/illinois_snapshot_2026_10_02_213328/manifest.json
  -> analyze_seasonal_free_back.py
  -> seasonal_free_back/ reports, CSVs, and figures
  -> build_research_presentation.py --seasonal
  -> seasonal_free_back/presentation/ PDF, PowerPoint, and notes
```

[Reproduction instructions](reproduction.md) list the frozen inputs and commands.
