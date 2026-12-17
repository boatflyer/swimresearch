# Research guide

The primary study and historical studies answer different questions. Matching
filenames or similar coefficients do not make their outputs duplicate analyses.

## Primary seasonal freestyle–backstroke study

Read the full report (`output/illinois_snapshot_2026_10_02_213328/seasonal_free_back/report.md` in the local workspace)
before interpreting estimates. Its source is the frozen October 2, 2026
Illinois snapshot, not the continually growing live scraper database.

The question is whether typical seasonal 100 freestyle and backstroke performance
remain associated conditional on available other-stroke performance indicators.
The design uses five predefined September 1–August 31 seasons starting in
2021–2025, ordinary valid races, linked swimmer identities, recorded ages 8–19,
and separate female/male and SCY/LCM analyses. The first nominal season lacks
its opening September in the frozen source; September 2026 is excluded as the
start of an incomplete season.

Free/back need not occur at the same meet. One or both seasonal breaststroke/fly
indicators suffice. Neither target stroke constructs or imputes the skill
controls. Observed-indicator patterns have separate fitted regressions.
Swimmer-seasons without an independent indicator are counted and described
separately, not silently included in the skill-adjusted result.

Race normalization handles age, season timing, rounds, and meet differences.
Meet calibration uses within-swimmer-season contrasts and shrinks weak offsets.
Scores are averaged equally within each meet, then equally across meets. Each
swimmer-season contributes one pair with equal point-estimate weight. Four
hundred crossed swimmer/meet bootstrap draws refit all estimation stages.
The supporting race count is not a count of independent swimmers.

The primary cohort has 67,818 supporting races and 11,839 swimmer-seasons across
four separate strata. Correlations of approximately .58–.61 remain positive
with uncertainty intervals above zero. Holding out entire swimmers reduces
backstroke prediction error by approximately 19–21% when freestyle is added.
This evaluates concurrent seasonal prediction, not future-meet accuracy.

Requiring both indicators yields approximately .45–.49. Incomplete ability
measurement, different selection, and reduced contemporaneous matching can
explain part of the difference. A positive residual association does not show
that all general ability has been removed or that freestyle training causes
backstroke improvement. Averaging percentiles of all four strokes as a control
would contain the target performances and create a mathematical dependency;
that proposed adjustment has not been implemented.

The report gives broad/narrow comparisons, seasonal bests as a sensitivity,
timing restrictions, repeat-meet subsets, meet-calibration alternatives,
availability patterns, split-half consistency, and all retention counts.
See [reproduction.md](reproduction.md) for scripts and verification.

## Historical stroke-correlation analyses

All links below use the same frozen snapshot.

| Analysis | Scope and role | Report |
|---|---|---|
| Six-pair skill adjustment | All six pairs, controlling for the other two strokes; same-meet all-four cohort; rank and log-time specifications | stroke_skill (`output/illinois_snapshot_2026_10_02_213328/stroke_skill/report.md` in the local workspace) |
| Direct free/back adjustment | Earlier same-meet free/back investigation; retained as the narrower comparison | free_back_skill (`output/illinois_snapshot_2026_10_02_213328/free_back_skill/report.md` in the local workspace) |
| Baseline and extensions | Original stroke/related specifications and historical inference family | baseline (`output/illinois_snapshot_2026_10_02_213328/report.md` in the local workspace), extensions (`output/illinois_snapshot_2026_10_02_213328/stroke_extensions/report.md` in the local workspace) |
| Completed-meet sensitivity | Restricts provisional collection to completed meets | report (`output/illinois_snapshot_2026_10_02_213328/completed_meets_sensitivity/report.md` in the local workspace) |

The six-pair study contains 120 specifications across six pairs and four
sex/course groups. Twelve earlier specifications are counted once in its
184-test historical Holm family. The seasonal analysis uses pointwise bootstrap
intervals and does not silently extend that p-value family.

The historical narrow window extends through September 2026; the new seasonal
window ends August 31. Their differences are descriptive, rather than a
controlled experiment in sample size.

The six pairs are free/back, free/breast, free/fly, back/breast, back/fly, and
breast/fly. The expanded seasonal design currently applies only to free/back.

## Other research tracks

| Track | Reports | Interpretation |
|---|---|---|
| Illinois championships | report (`output/illinois_championships/report.md` in the local workspace) | Selected official meet participants; seasonal marks and courses kept separate |
| Longitudinal improvement | report (`output/illinois_longitudinal/report.md` in the local workspace), adjusted pilot (`output/illinois_longitudinal/adjusted_improvement.md` in the local workspace), stroke trends (`output/illinois_longitudinal/stroke_trends.md` in the local workspace) | Uneven linked histories and annual bests; descriptive developmental associations |
| Pacing and split evenness | pacing report (`output/illinois_pacing/report.md` in the local workspace) and other reports in that directory | Validated splits and selected comparisons; not causal coaching targets |
| Masters and youth cohorts | USMS (`output/usms/report.md` in the local workspace), LENEX youth (`output/lenex_youth/report.md` in the local workspace) | Different populations and observation windows; do not pool their coefficients |
| World Aquatics | report (`output/world_aquatics/report.md` in the local workspace) | Elite all-time ranking selection, distinct from the Illinois cohort |
| Synthetic demo | report (`output/demo/report.md` in the local workspace) | Pipeline demonstration, not empirical evidence |

The original workspace retains the detailed source assessment and historical acquisition records.
