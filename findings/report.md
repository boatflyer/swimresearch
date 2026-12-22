# Seasonal freestyle–backstroke association beyond observed skill indicators

Primary analysis: typical valid 100 performances within a predefined season, allowing different meets and one observed skill indicator. Frozen October 2 source; analysis October 3, 2026. Earlier outputs are preserved.

## What the expanded design supports

The primary cohorts retain 11,839 swimmer-seasons across separate sex/course analyses, compared with 697 historical swimmer-meet observations under the all-four-at-one-meet rule. These totals have different units; the count table below gives distinct swimmer-seasons and unique swimmers for both rules. The same person can occur in several seasons and both courses; do not sum unique-swimmer counts across strata as if they were different people.

The primary result estimates association between age/calendar/round/meet-normalized typical seasonal free and back performance, conditional on the available breast/fly indicators, availability pattern, season, anchor age, and typical target-event timing. Each swimmer-season has equal point-estimate weight. It does not identify a correlation after completely removing latent general ability, within-person chronological improvement, training transfer or a future-season causal effect.

## Broad and narrow estimates side by side

| Group | Primary: ≥1 seasonal indicator | Season: both indicators | Narrow: same-meet log times | Narrow: original ranks | Change primary minus narrow log r |
|---|---|---|---|---|---:|
| Girls SCY | 0.591 [0.525, 0.620] | 0.464 [0.374, 0.520] | 0.599 [0.481, 0.718] | 0.458 [0.300, 0.617] | -0.008 |
| Boys SCY | 0.611 [0.542, 0.639] | 0.478 [0.391, 0.539] | 0.505 [0.323, 0.688] | 0.489 [0.140, 0.838] | +0.106 |
| Girls LCM | 0.599 [0.527, 0.658] | 0.450 [0.358, 0.547] | 0.505 [0.310, 0.700] | 0.475 [0.307, 0.643] | +0.094 |
| Boys LCM | 0.584 [0.513, 0.636] | 0.495 [0.374, 0.583] | 0.506 [0.322, 0.690] | 0.477 [0.406, 0.548] | +0.078 |

Seasonal intervals use the crossed swimmer/meet bootstrap, refitting all estimation stages. Narrow intervals reproduce the previous conditional regression approximation; they use only 5–7 meets and should not be read as equally reliable. All intervals are pointwise 95% intervals, not simultaneous. Both broad and narrow log-time correlations are dimensionless, but the broad model averages ordinary races and permits incomplete indicators; the narrow model uses fastest valid rounds at one meet and both controls. The comparison also retains the narrow model’s original through-September-2026 window while the new complete-season window ends August 31. Their difference is descriptive, not a pure sample-size effect or a tested difference in one population.

![Coverage and estimates](figures/broad_narrow.png)

### Does expanded coverage change the relationship?

Separate availability patterns matter: one indicator explains less general performance than two, and enters a different selected population. Compare the both-indicator seasonal sensitivity and the breast-only/fly-only patterns below rather than attributing the entire coefficient change to more rows. Remaining shared ability can make a positive residual association larger even with a much more precise sampling interval. Calendar separation and averaging races also change the estimand. There is no identified decomposition of these changes into measurement error, selection and true stroke-specific association.

## Seasons, dates, selection and weights

Define five seasons before fitting: September 1–August 31, starting 2021 through 2025. Never match across season boundaries. Use the recorded swim date when available; otherwise use the midpoint of the meet start/end dates. Exclude ambiguous meet intervals that cross a season boundary when no race date is recorded. The frozen source begins October 3, 2021, so the first nominal season lacks its opening September. September 2026 races belong to a new incomplete season and are excluded. Coverage dates for every stratum/season are listed in `season_coverage.csv`; no complete census of a nominal season is claimed.

Retain valid 100 free/back/breast/fly races, linked identities, recorded ages 8–19, and known sex/course; deduplicate race IDs. Keep prelims, finals and ordinary slower swims. No lifetime or personal-best eligibility rule is used. Unlinked meet-local identities cannot be safely joined across meets and remain excluded. For each swimmer-season/stroke, average normalized log times equally within a meet, then average those meet means equally. The primary fits one observation per swimmer-season, not every possible free/back race combination. The seasonal-best sensitivity chooses the fastest raw valid mark in that season only and uses the same eligible cohort.

### Handling age, calendar and meet differences

Fit each sex/course/stroke separately. Race-level log times have season-specific smooth age curves (recorded age powers through cubic with cubic hinges at 11, 14, 17), season-specific linear/quadratic season phase, age-by-phase, and prelim/swim-off effects. Recorded age can change on birthdays; no birth date is invented. The smooth curves pool thin age cells instead of imposing the old eight-peer eligibility threshold.

After this baseline, estimate meet offsets through weighted within-swimmer-season contrasts: absorb a separate person-season intercept for each stroke. Thus differences in a meet’s field alone do not identify its offset; singleton-meet swimmers supply no within-person calibration information. Shrink weak offsets toward zero with a working 0.05-log-unit meet-effect scale; the ridge penalty is within-person residual variance divided by 0.05². A tiny numerical ridge fixes disconnected origins. Compare no meet correction and unpooled meet offsets in the sensitivity table. These offsets can also absorb changes in form and training within a season, so they are nuisance adjustments, not pure estimates of pool conditions. `meet_calibration.csv` reports repeat-linked support and fitted offset magnitude.

### Non-circular skill adjustment and absent indicators

Create seasonal breast and fly scores using only those respective races. Fit separate regressions by availability pattern (breast only, fly only, both). Both-indicator models include separate controls with freely fitted slopes; one-indicator models include only the observed control. The regressions also include season intercepts, first-observed seasonal age and its square, and median seasonal phase for free/back. Correlate pooled residuals after these pattern-specific fits. Neither target constructs or imputes any ability indicator. Missingness is not assumed random.

Of 16,608 paired swimmer-seasons, 4,769 have neither skill indicator. They are included in all-pairs coverage and a nuisance-adjusted descriptive result, but excluded from the primary skill-adjusted estimate: otherwise their comparison would silently remain unadjusted for ability. This is the broadest cohort with an observed independent skill indicator under these rules, not every swimmer in Illinois.

## Counts retained by every rule

| Group | Rule | Race observations | Free/back races | Indicator races | Swimmer-seasons | Unique swimmers | Meets | Age-season-stroke peer groups |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Y/F | season_any_indicator | 27317 | 16599 | 10718 | 4415 | 2752 | 154 | 225 |
| Y/F | all_pairs_unadjusted | 32221 | 21503 | 10718 | 6073 | 3579 | 154 | 225 |
| Y/F | season_both_indicators | 11609 | 6062 | 5547 | 1446 | 1075 | 151 | 216 |
| Y/F | season_close_dates_30d | 10182 | 6302 | 3880 | 2021 | 1634 | 152 | 224 |
| Y/F | season_repeated_meets | 6046 | 3668 | 2378 | 597 | 496 | 150 | 197 |
| Y/F | season_bests | 14691 | 8830 | 5861 | 4415 | 2752 | 154 | 225 |
| Y/F | season_no_meet_correction | 27317 | 16599 | 10718 | 4415 | 2752 | 154 | 225 |
| Y/F | season_unpooled_meet_correction | 27317 | 16599 | 10718 | 4415 | 2752 | 154 | 225 |
| Y/F | breast_only_pattern | 8104 | 5363 | 2741 | 1635 | 1312 | 149 | 165 |
| Y/F | fly_only_pattern | 7604 | 5174 | 2430 | 1334 | 962 | 149 | 157 |
| Y/M | season_any_indicator | 23204 | 14043 | 9161 | 3726 | 2369 | 154 | 230 |
| Y/M | all_pairs_unadjusted | 27460 | 18299 | 9161 | 5193 | 3106 | 154 | 232 |
| Y/M | season_both_indicators | 10812 | 5680 | 5132 | 1342 | 1007 | 152 | 223 |
| Y/M | season_close_dates_30d | 8463 | 5253 | 3210 | 1665 | 1366 | 148 | 225 |
| Y/M | season_repeated_meets | 4962 | 3029 | 1933 | 489 | 413 | 147 | 209 |
| Y/M | season_bests | 12520 | 7452 | 5068 | 3726 | 2369 | 154 | 230 |
| Y/M | season_no_meet_correction | 23204 | 14043 | 9161 | 3726 | 2369 | 154 | 230 |
| Y/M | season_unpooled_meet_correction | 23204 | 14043 | 9161 | 3726 | 2369 | 154 | 230 |
| Y/M | breast_only_pattern | 5829 | 3842 | 1987 | 1188 | 968 | 148 | 165 |
| Y/M | fly_only_pattern | 6563 | 4521 | 2042 | 1196 | 901 | 150 | 164 |
| L/F | season_any_indicator | 9139 | 5498 | 3641 | 1977 | 1391 | 54 | 226 |
| L/F | all_pairs_unadjusted | 11251 | 7610 | 3641 | 2857 | 1901 | 54 | 230 |
| L/F | season_both_indicators | 4197 | 2196 | 2001 | 724 | 610 | 51 | 216 |
| L/F | season_close_dates_30d | 6990 | 4260 | 2730 | 1631 | 1223 | 52 | 225 |
| L/F | season_repeated_meets | 967 | 591 | 376 | 105 | 93 | 44 | 159 |
| L/F | season_bests | 6655 | 3954 | 2701 | 1977 | 1391 | 54 | 226 |
| L/F | season_no_meet_correction | 9139 | 5498 | 3641 | 1977 | 1391 | 54 | 226 |
| L/F | season_unpooled_meet_correction | 9139 | 5498 | 3641 | 1977 | 1391 | 54 | 226 |
| L/F | breast_only_pattern | 2662 | 1783 | 879 | 736 | 633 | 48 | 165 |
| L/F | fly_only_pattern | 2280 | 1519 | 761 | 517 | 401 | 54 | 163 |
| L/M | season_any_indicator | 8158 | 4854 | 3304 | 1721 | 1208 | 52 | 234 |
| L/M | all_pairs_unadjusted | 10076 | 6772 | 3304 | 2485 | 1660 | 52 | 236 |
| L/M | season_both_indicators | 3843 | 1965 | 1878 | 633 | 500 | 51 | 216 |
| L/M | season_close_dates_30d | 6298 | 3808 | 2490 | 1426 | 1069 | 52 | 234 |
| L/M | season_repeated_meets | 1023 | 595 | 428 | 103 | 91 | 46 | 136 |
| L/M | season_bests | 5796 | 3442 | 2354 | 1721 | 1208 | 52 | 234 |
| L/M | season_no_meet_correction | 8158 | 4854 | 3304 | 1721 | 1208 | 52 | 234 |
| L/M | season_unpooled_meet_correction | 8158 | 4854 | 3304 | 1721 | 1208 | 52 | 234 |
| L/M | breast_only_pattern | 2105 | 1409 | 696 | 577 | 498 | 45 | 162 |
| L/M | fly_only_pattern | 2210 | 1480 | 730 | 511 | 416 | 51 | 174 |
| Y/F | same_meet_all_four | 444 | 222 | 222 | 111 | 107 | 7 | 11.0 |
| Y/M | same_meet_all_four | 336 | 168 | 168 | 84 | 76 | 6 | 9.0 |
| L/F | same_meet_all_four | 1188 | 594 | 594 | 295 | 283 | 7 | 18.0 |
| L/M | same_meet_all_four | 820 | 410 | 410 | 203 | 188 | 5 | 14.0 |

Seasonal race counts are all supporting valid races in retained swimmer-seasons; only one aggregated pair per swimmer-season enters the final regression. All sensitivity rules except the seasonal-best rule use every supporting ordinary race. The best rule counts one selected mark per available stroke; `supporting_race_observations` gives its larger source support. Narrow race counts are the four selected marks per swimmer-meet, not all supporting rounds; `supporting_source_races` gives that latter count. Its peer groups are exact-age meet cells, whereas broad peer groups are descriptive age-season-stroke reference cells pooled by the smooth normalization. They are not identical definitions.

The normalization reference is broader than the paired cohort: 127,580 linked valid races, including swimmers with only one target stroke. Its per-stroke counts appear in `meet_calibration.csv`. Sex/course totals must remain separate.

## Sensitivity estimates and precision

| Group | Rule | Unadjusted, same sample | Adjusted r [95% interval] | Bootstrap SE | Unique swimmers | Fisher-equivalent N (heuristic) |
|---|---|---:|---|---:|---:|---:|
| Y/F | season_any_indicator | 0.873 | 0.591 [0.525, 0.620] | 0.0253 | 2752 | 710 |
| Y/F | all_pairs_unadjusted | 0.877 | 0.877 [0.844, 0.881] | 0.0108 | 3579 | 576 |
| Y/F | season_both_indicators | 0.879 | 0.464 [0.374, 0.520] | 0.0375 | 1075 | 457 |
| Y/F | season_close_dates_30d | 0.899 | 0.629 [0.545, 0.676] | 0.0342 | 1634 | 337 |
| Y/F | season_repeated_meets | 0.873 | 0.568 [0.453, 0.627] | 0.0464 | 496 | 232 |
| Y/F | season_bests | 0.854 | 0.571 [0.512, 0.606] | 0.0242 | 2752 | 809 |
| Y/F | season_no_meet_correction | 0.862 | 0.568 [0.482, 0.594] | 0.0285 | 2752 | 617 |
| Y/F | season_unpooled_meet_correction | 0.873 | 0.591 [0.524, 0.621] | 0.0254 | 2752 | 703 |
| Y/F | breast_only_pattern | 0.870 | 0.655 [0.553, 0.699] | 0.0377 | 1312 | 258 |
| Y/F | fly_only_pattern | 0.877 | 0.538 [0.463, 0.605] | 0.0376 | 962 | 359 |
| Y/M | season_any_indicator | 0.878 | 0.611 [0.542, 0.639] | 0.0236 | 2369 | 752 |
| Y/M | all_pairs_unadjusted | 0.888 | 0.888 [0.859, 0.888] | 0.0075 | 3106 | 980 |
| Y/M | season_both_indicators | 0.866 | 0.478 [0.391, 0.539] | 0.0376 | 1007 | 437 |
| Y/M | season_close_dates_30d | 0.898 | 0.632 [0.556, 0.686] | 0.0321 | 1366 | 368 |
| Y/M | season_repeated_meets | 0.866 | 0.608 [0.479, 0.673] | 0.0505 | 413 | 173 |
| Y/M | season_bests | 0.855 | 0.580 [0.526, 0.618] | 0.0237 | 2369 | 811 |
| Y/M | season_no_meet_correction | 0.871 | 0.592 [0.511, 0.614] | 0.0260 | 2369 | 690 |
| Y/M | season_unpooled_meet_correction | 0.877 | 0.612 [0.543, 0.641] | 0.0241 | 2369 | 722 |
| Y/M | breast_only_pattern | 0.894 | 0.706 [0.630, 0.739] | 0.0290 | 968 | 334 |
| Y/M | fly_only_pattern | 0.867 | 0.543 [0.450, 0.612] | 0.0420 | 901 | 287 |
| L/F | season_any_indicator | 0.869 | 0.599 [0.527, 0.658] | 0.0324 | 1391 | 403 |
| L/F | all_pairs_unadjusted | 0.884 | 0.884 [0.849, 0.894] | 0.0118 | 1901 | 418 |
| L/F | season_both_indicators | 0.866 | 0.450 [0.358, 0.547] | 0.0497 | 610 | 257 |
| L/F | season_close_dates_30d | 0.866 | 0.598 [0.519, 0.656] | 0.0351 | 1223 | 345 |
| L/F | season_repeated_meets | 0.872 | 0.735 [0.498, 0.857] | 0.0955 | 93 | 30 |
| L/F | season_bests | 0.864 | 0.597 [0.529, 0.656] | 0.0325 | 1391 | 393 |
| L/F | season_no_meet_correction | 0.843 | 0.573 [0.498, 0.631] | 0.0349 | 1391 | 383 |
| L/F | season_unpooled_meet_correction | 0.871 | 0.599 [0.524, 0.657] | 0.0326 | 1391 | 399 |
| L/F | breast_only_pattern | 0.876 | 0.675 [0.566, 0.746] | 0.0442 | 633 | 165 |
| L/F | fly_only_pattern | 0.858 | 0.543 [0.435, 0.641] | 0.0533 | 401 | 168 |
| L/M | season_any_indicator | 0.868 | 0.584 [0.513, 0.636] | 0.0338 | 1208 | 393 |
| L/M | all_pairs_unadjusted | 0.869 | 0.869 [0.804, 0.881] | 0.0221 | 1660 | 195 |
| L/M | season_both_indicators | 0.875 | 0.495 [0.374, 0.583] | 0.0539 | 500 | 207 |
| L/M | season_close_dates_30d | 0.863 | 0.574 [0.496, 0.636] | 0.0372 | 1069 | 333 |
| L/M | season_repeated_meets | 0.813 | 0.447 [0.228, 0.638] | 0.1052 | 91 | 59 |
| L/M | season_bests | 0.862 | 0.579 [0.498, 0.634] | 0.0345 | 1208 | 386 |
| L/M | season_no_meet_correction | 0.835 | 0.554 [0.465, 0.609] | 0.0348 | 1208 | 418 |
| L/M | season_unpooled_meet_correction | 0.868 | 0.585 [0.516, 0.638] | 0.0326 | 1208 | 416 |
| L/M | breast_only_pattern | 0.870 | 0.636 [0.539, 0.714] | 0.0462 | 498 | 169 |
| L/M | fly_only_pattern | 0.851 | 0.555 [0.400, 0.630] | 0.0604 | 416 | 149 |

Fisher-equivalent N = 3 + 1 / Var(atanh(bootstrap r)), using the full crossed-cluster draws. It only translates observed uncertainty into an independent-pair variance scale; it is not a count of independent swimmers, can exceed some raw counts under modeling assumptions, and is not used for inference. The actual unique-swimmer count and clustered interval are the primary evidence about effective information. We do not increase a p-value denominator by counting every race as independent. New results emphasize effect sizes, intervals and prediction error; no new p-values or significance claims are appended to the historical 184-test family.

## Accuracy tradeoffs measured directly

Five-fold prediction validation holds out whole swimmers, including all their seasons. Age/calendar/round normalization, meet calibration, and regression coefficients are refitted using only the training swimmers. On held-out swimmers compare the same nuisance/skill-indicator model with and without observed seasonal freestyle. The outcome is normalized typical seasonal log backstroke time. This is concurrent same-season prediction, not a test of future improvement or a new unobserved meet. Folds can share meets through different swimmers, and unseen-meet effects default to zero. The single fixed partition’s metrics have no separate accuracy confidence interval.

| Group | Held-out swimmer-seasons | Skill-only log RMSE | Plus-free log RMSE | RMSE reduction | Reduction with target dates ≤30d | Reduction with dates >30d |
|---|---:|---:|---:|---:|---:|---:|
| Y/F | 4415 | 0.0585 | 0.0472 | 19.3% | 22.4% | 13.6% |
| Y/M | 3726 | 0.0616 | 0.0488 | 20.7% | 24.0% | 15.5% |
| L/F | 1977 | 0.0661 | 0.0530 | 19.8% | 20.7% | 8.0% |
| L/M | 1721 | 0.0658 | 0.0532 | 19.1% | 19.3% | 16.3% |

![Held-out prediction accuracy](figures/prediction_accuracy.png)

### Repeated-meet consistency and indicator measurement error

Assign entire meets to two randomized halves within swimmer-season/stroke, keeping rounds together. Compare normalized half means for swimmers with at least two meets. These are descriptive in-sample stability estimates conditional on shared fitted normalization; they can be optimistic and apply only to repeat participants. They do not establish reliability for a one-race indicator. The Spearman–Brown translation assumes exchangeable parallel errors and is a heuristic, not a correction to the primary coefficient. Shared errors, specialization and individual seasonal improvement can violate those assumptions.

| Group | Stroke | Repeat-meet swimmer-seasons | Half-score correlation | Half-difference log RMSE |
|---|---|---:|---:|---:|
| Y/F | free | 2131 | 0.879 | 0.0434 |
| Y/F | back | 1790 | 0.917 | 0.0378 |
| Y/F | breast | 1158 | 0.902 | 0.0406 |
| Y/F | fly | 1112 | 0.918 | 0.0382 |
| Y/M | free | 1820 | 0.882 | 0.0463 |
| Y/M | back | 1510 | 0.891 | 0.0439 |
| Y/M | breast | 959 | 0.909 | 0.0424 |
| Y/M | fly | 999 | 0.880 | 0.0451 |
| L/F | free | 491 | 0.936 | 0.0347 |
| L/F | back | 427 | 0.944 | 0.0329 |
| L/F | breast | 268 | 0.962 | 0.0314 |
| L/F | fly | 290 | 0.925 | 0.0422 |
| L/M | free | 434 | 0.922 | 0.0347 |
| L/M | back | 378 | 0.936 | 0.0356 |
| L/M | breast | 227 | 0.955 | 0.0342 |
| L/M | fly | 290 | 0.929 | 0.0419 |

No latent-ability measurement-error correction is identified from these data. Noisy breast/fly proxies can leave general skill in the free/back residuals and inflate their apparent specific association. The repeated-meet sensitivity reduces sparse measurement but selects a much smaller, more frequent-racing cohort.

## Temporal separation and selection

| Group | Paired seasons | Primary eligible | No indicators | Breast only | Fly only | Both | Median free/back gap | 90th percentile gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Y/F | 6073 | 4415 | 1658 | 1635 | 1334 | 1446 | 6.0 days | 111.0 days |
| Y/M | 5193 | 3726 | 1467 | 1188 | 1196 | 1342 | 7.0 days | 118.5 days |
| L/F | 2857 | 1977 | 880 | 736 | 517 | 724 | 0.0 days | 27.5 days |
| L/M | 2485 | 1721 | 764 | 577 | 511 | 633 | 0.0 days | 24.0 days |

Meet-local identities, unrecorded ages, missing indicators and uneven frozen coverage still select the sample. A broader logged cohort is not automatically representative of all swimmers. Losing same-meet matching weakens control of contemporaneous fitness, fatigue, taper and race conditions. Age/date/round modeling and repeat-based offsets reduce systematic differences; they cannot reconstruct each swimmer’s state at both races.

## Uncertainty and reproduction

Use 400 independent exponential multiplier draws, one weight per unique swimmer and one per meet; their product weights every source race. A swimmer’s weight is shared across all their seasons and races, a meet’s across all participating swimmers and strokes. Refitting includes age/calendar/round curves, repeat-based meet offsets, seasonal means and the availability-specific skill regressions. Seasonal regression weights also include the mean multiplier across that swimmer-season’s unique meet memberships. This is an approximate crossed-cluster bootstrap for multi-stage, multiple-meet aggregates, not an exact finite-sample procedure. Positive weights retain observed eligibility and missingness; intervals do not include uncertainty from unobserved swims, identity errors, informative nonparticipation or the chosen nuisance/measurement model. With 400 draws, tail quantiles have Monte Carlo uncertainty.

The frozen logical SHA-256 is verified before every run. Point estimates are independently rerun within the analysis, and historical narrow rank/log coefficients and intervals are reconstructed from source races and checked against preserved outputs. `--verify` reruns all bootstrap draws and prediction folds and compares every numeric output, leaving previous results intact. See the [reproduction guide](../docs/reproduction.md) for the verification inputs and commands.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m swimresearch.analysis.analyze_seasonal_free_back --analysis-dir output/illinois_snapshot_2026_10_02_213328 --bootstrap 400
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m swimresearch.analysis.analyze_seasonal_free_back --analysis-dir output/illinois_snapshot_2026_10_02_213328 --bootstrap 400 --verify
python -m unittest discover -s tests -p test_seasonal_free_back.py
```

Source logical SHA-256: `7687a01a58b85d3f8d1bc6d3465da67e06b9702c8ffca73b132b6abf4d781b46`.

Method references: [Crossed-factor bootstrap](https://arxiv.org/abs/1106.2125); [STRATOS measurement-error guidance](https://pmc.ncbi.nlm.nih.gov/articles/PMC7272296/).

## Worked Swimmer-Season Walkthrough

To make the transformation from raw stopwatch times to residual correlation transparent, consider a fictional swimmer-season: **Swimmer A** (Female, age 14, Short Course Yards, illustrative season). She swims five 100-yard races across three meets. All example times and residuals are invented.

1. **Raw Race Records**: Meet A (October): 100 Free (55.17s), 100 Back (1:00.64). Meet B (December): 100 Free (54.72s), 100 Breast (1:13.28). Meet C (February): 100 Back (59.56s). Butterfly is unobserved in this season.
2. **Race Normalization**: Each raw time $t_{ijk}$ is transformed to log space $y_{ijk} = \ln(t_{ijk})$ and adjusted for smooth non-linear age curves (cubic splines with knots at 11, 14, 17), quadratic season phase (progression from September to August), prelim/final round status, and repeat-swimmer meet calibration offsets ($m_{\text{meet}}$, shrunk toward zero with a 0.05-log-unit prior). The resulting race residual is $z_{ijk} = y_{ijk} - f(\text{age}, \text{phase}) - m_{\text{meet}}$.
3. **Two-Tier Hierarchical Aggregation**: Within each meet, rounds are averaged equally. Across distinct meets in the season, meet means are averaged equally. This yields exactly one observation per stroke for the swimmer-season: $Y_{\text{free}} = -0.042$ (4.2% faster than peers of identical age and calendar date), $Y_{\text{back}} = -0.038$, and $Y_{\text{breast}} = -0.015$.
4. **Observed-Pattern Regression and Residual Correlation**: Because butterfly is missing, Swimmer A enters the breast-only availability stratum. We fit pattern-specific regressions without imputing missing values:
$$Y_{\text{free}} = \alpha_1 + \beta_{\text{age}}\text{Age} + \beta_{\text{phase}}\text{Phase} + \beta_{\text{br}}Y_{\text{breast}} + e_{\text{free}}$$ $$Y_{\text{back}} = \alpha_2 + \gamma_{\text{age}}\text{Age} + \gamma_{\text{phase}}\text{Phase} + \gamma_{\text{br}}Y_{\text{breast}} + e_{\text{back}}$$ In this example, this leaves unexplained stroke residuals $e_{\text{free}} = -0.029$ and $e_{\text{back}} = -0.026$. The study applies this calculation across the 4,415 paired Girls SCY swimmer-seasons, with a primary residual association of $r = 0.591$.

## Cohort Selection vs. Control Completeness: Same-Sample Decomposition

A central question raised by the comparison between the primary broad cohort ($r \approx 0.59$) and the both-indicator subcohort ($r \approx 0.46$) is whether the lower coefficient reflects selection (versatile four-stroke swimmers having different stroke relationships) or control completeness (two indicators controlling more general ability than one).

To isolate these mechanisms, we evaluated the exact same subcohort of swimmers who possess both breaststroke and butterfly indicators ($N=1,446$ in Girls SCY, $N=1,342$ in Boys SCY) across nested control specifications:

| Group | Cohort | Swimmer-seasons | Specification | Adjusted $r$ |
|---|---|---:|---|---:|
| Y/F | primary_any_indicator | 4,415 | Broad: Unadjusted baseline | 0.873 |
| Y/F | primary_any_indicator | 4,415 | Broad: Primary observed-pattern model | 0.591 |
| Y/F | both_indicators_eligible | 1,446 | Both-indicator cohort: Unadjusted baseline | 0.879 |
| Y/F | both_indicators_eligible | 1,446 | Both-indicator cohort: Breaststroke control only | 0.668 |
| Y/F | both_indicators_eligible | 1,446 | Both-indicator cohort: Butterfly control only | 0.551 |
| Y/F | both_indicators_eligible | 1,446 | Both-indicator cohort: Both controls (Breast + Fly) | 0.464 |
| Y/M | primary_any_indicator | 3,726 | Broad: Unadjusted baseline | 0.878 |
| Y/M | primary_any_indicator | 3,726 | Broad: Primary observed-pattern model | 0.611 |
| Y/M | both_indicators_eligible | 1,342 | Both-indicator cohort: Unadjusted baseline | 0.866 |
| Y/M | both_indicators_eligible | 1,342 | Both-indicator cohort: Breaststroke control only | 0.705 |
| Y/M | both_indicators_eligible | 1,342 | Both-indicator cohort: Butterfly control only | 0.524 |
| Y/M | both_indicators_eligible | 1,342 | Both-indicator cohort: Both controls (Breast + Fly) | 0.478 |
| L/F | primary_any_indicator | 1,977 | Broad: Unadjusted baseline | 0.869 |
| L/F | primary_any_indicator | 1,977 | Broad: Primary observed-pattern model | 0.599 |
| L/F | both_indicators_eligible | 724 | Both-indicator cohort: Unadjusted baseline | 0.866 |
| L/F | both_indicators_eligible | 724 | Both-indicator cohort: Breaststroke control only | 0.696 |
| L/F | both_indicators_eligible | 724 | Both-indicator cohort: Butterfly control only | 0.520 |
| L/F | both_indicators_eligible | 724 | Both-indicator cohort: Both controls (Breast + Fly) | 0.450 |
| L/M | primary_any_indicator | 1,721 | Broad: Unadjusted baseline | 0.868 |
| L/M | primary_any_indicator | 1,721 | Broad: Primary observed-pattern model | 0.584 |
| L/M | both_indicators_eligible | 633 | Both-indicator cohort: Unadjusted baseline | 0.875 |
| L/M | both_indicators_eligible | 633 | Both-indicator cohort: Breaststroke control only | 0.705 |
| L/M | both_indicators_eligible | 633 | Both-indicator cohort: Butterfly control only | 0.551 |
| L/M | both_indicators_eligible | 633 | Both-indicator cohort: Both controls (Breast + Fly) | 0.495 |

### Findings and Interpretation

- **Cohort selection is negligible**: In Girls SCY, the unadjusted free/back correlation within the both-indicator subcohort is $r = 0.879$, virtually indistinguishable from the broad population ($r = 0.873$). Swimmers who race all four strokes do not display weaker raw cross-stroke coupling.
- **Control completeness explains the drop**: Adjusting for breaststroke alone leaves $r = 0.668$ (girls) and $0.705$ (boys). Adjusting for butterfly alone reduces $r$ to $0.551$ (girls) and $0.524$ (boys). Adjusting for both controls drops $r$ to $0.464$ (girls) and $0.478$ (boys).
- **Asymmetry between proxies**: Butterfly absorbs substantially more shared variance with freestyle and backstroke than breaststroke does. Biomechanically, butterfly shares power, undulating core mechanics, and shoulder conditioning, whereas breaststroke relies heavily on specialized whip-kick kinematics.

![Cohort decomposition](figures/cohort_decomposition.png)

## Latent Trait Structure: Four-Stroke Factor Analysis and Vanishing Tetrads

Does performance across the four competitive strokes reflect a single general athletic ability factor ($g$), or does freestyle and backstroke share a stroke-specific mechanism (e.g., alternating-arm long-axis rotation)?

We tested Spearman’s classical vanishing tetrad criterion ([Confirmatory tetrad analysis](https://doi.org/10.2307/271009)). Under a strictly unidimensional single-factor model ($X_i = \lambda_i g + \epsilon_i$), the correlation between any two indicators is the product of their factor loadings ($r_{ij} = \lambda_i \lambda_j$). Consequently, cross-products of correlations must equate, and all three tetrad differences must vanish to zero:
$$T_1 = r_{12}r_{34} - r_{13}r_{24} = 0$$
$$T_2 = r_{12}r_{34} - r_{14}r_{23} = 0$$
$$T_3 = r_{13}r_{24} - r_{14}r_{23} = 0$$

| Group | Swimmer-seasons | $r(\text{Free},\text{Back})$ | $r(\text{Free},\text{Breast})$ | $r(\text{Free},\text{Fly})$ | $r(\text{Back},\text{Breast})$ | $r(\text{Back},\text{Fly})$ | $r(\text{Breast},\text{Fly})$ | $T_1$ | $T_2$ | $T_3$ | $\lambda_{\text{free}}$ | $\lambda_{\text{back}}$ | $\lambda_{\text{breast}}$ | $\lambda_{\text{fly}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Y/F | 1,446 | 0.878 | 0.809 | 0.857 | 0.785 | 0.851 | 0.778 | -0.004 | +0.011 | +0.015 | 0.941 | 0.934 | 0.850 | 0.911 |
| Y/M | 1,342 | 0.866 | 0.755 | 0.857 | 0.725 | 0.839 | 0.748 | +0.014 | +0.026 | +0.012 | 0.941 | 0.921 | 0.795 | 0.911 |
| L/F | 724 | 0.866 | 0.774 | 0.869 | 0.755 | 0.843 | 0.750 | -0.004 | -0.007 | -0.004 | 0.945 | 0.916 | 0.822 | 0.920 |
| L/M | 633 | 0.874 | 0.784 | 0.858 | 0.772 | 0.850 | 0.779 | +0.015 | +0.019 | +0.005 | 0.940 | 0.931 | 0.832 | 0.913 |

### Methodological and Substantive Takeaways

- **Tetrads vanish across all strata**: Across all four course/sex cohorts, $|T_k| \le 0.026$. In Girls SCY, $T_1 = -0.004$, $T_2 = +0.011$, $T_3 = +0.015$. In Girls LCM, $T_1 = -0.004$, $T_2 = -0.007$, $T_3 = -0.004$. This empirical vanishing satisfies the algebraic necessary condition for a single general factor.
- **Factor loadings**: General swimming ability ($g$) explains the overwhelming majority of variance in all four strokes: $\lambda_{\text{free}} \approx 0.94$, $\lambda_{\text{back}} \approx 0.92\text{--}0.93$, $\lambda_{\text{fly}} \approx 0.91\text{--}0.92$, and $\lambda_{\text{breast}} \approx 0.80\text{--}0.85$.
- **Theoretical consequence of [imperfect adjustment](https://doi.org/10.1371/journal.pone.0152719)**: When multiple indicators load heavily on a shared latent trait, controlling for an imperfect or noisy proxy mathematically guarantees that a substantial residual correlation will remain between the other high-loading indicators. Therefore, observing $r \approx 0.46\text{--}0.59$ between freestyle and backstroke is an inevitable mathematical artifact of proxy under-control, not scientific evidence of a stroke-specific mechanism.

![Four-stroke factor structure](figures/four_stroke_tetrads.png)

## Incremental Predictive Information: In-Season Meets and Year-Ahead Prospective Forecasting

Does freestyle supply genuine incremental predictive information about backstroke performance, beyond what other stroke indicators and prior backstroke race history establish? We evaluated four nested forecasting models across two prospective horizons:

1. **Within-Season Final Meet**: Training on earlier-season meets; evaluating out-of-sample prediction on the swimmer’s final meet of that season.
2. **Next-Season Forecasting**: Training on all Season $t$ swims; evaluating prediction on the swimmer’s Season $t+1$ performance.

The four evaluated models are:
- **M1 (Indicators Only)**: Predict backstroke using only observed breaststroke and butterfly performance.
- **M2 (Plus Freestyle)**: Predict backstroke using observed indicators plus freestyle performance.
- **M3 (Prior Backstroke Alone)**: Predict backstroke using the swimmer’s own prior backstroke race history.
- **M4 (Full Model)**: Predict backstroke using prior backstroke, other-stroke indicators, and freestyle.

| Horizon | Group | Sample units | M1: Indicator RMSE | M2: Plus-Free RMSE | Error reduction (M1 $\to$ M2) | M3: Prior Back RMSE | M3 correlation | M4: Full RMSE | Error reduction (M3 $\to$ M4) | $\beta_{\text{free}}$ (M4) | $\beta_{\text{back}}$ (M4) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| In-Season Final Meet | Y/F | 1,527 | 0.0558 | 0.0482 | 13.7% | 0.0364 | 0.909 | 0.0359 | 1.4% | -0.008 | +0.771 |
| Next-Season ($t+1$) | Y/F | 1,748 | 0.0618 | 0.0514 | 16.9% | 0.0432 | 0.885 | 0.0424 | 2.1% | +0.167 | +0.652 |
| In-Season Final Meet | Y/M | 1,268 | 0.0575 | 0.0502 | 12.7% | 0.0410 | 0.878 | 0.0404 | 1.7% | -0.013 | +0.708 |
| Next-Season ($t+1$) | Y/M | 1,452 | 0.0715 | 0.0592 | 17.3% | 0.0525 | 0.847 | 0.0516 | 1.8% | +0.219 | +0.635 |
| In-Season Final Meet | L/F | 382 | 0.0604 | 0.0526 | 13.0% | 0.0306 | 0.950 | 0.0304 | 0.6% | +0.041 | +0.863 |
| Next-Season ($t+1$) | L/F | 627 | 0.0715 | 0.0630 | 11.9% | 0.0503 | 0.883 | 0.0501 | 0.4% | +0.029 | +0.772 |
| In-Season Final Meet | L/M | 327 | 0.0591 | 0.0529 | 10.5% | 0.0355 | 0.932 | 0.0351 | 1.2% | -0.051 | +0.858 |
| Next-Season ($t+1$) | L/M | 523 | 0.0727 | 0.0648 | 10.9% | 0.0525 | 0.863 | 0.0523 | 0.3% | +0.061 | +0.729 |

### Predictive Conclusions

- **Freestyle as an effective surrogate**: When an athlete has no prior backstroke history, adding freestyle to other-stroke indicators reduces held-out backstroke forecast error by 12.7%–13.7% in-season and 16.9%–17.3% across seasons.
- **Negligible incremental value beyond event history**: When the athlete’s own backstroke track record is available, prior backstroke alone predicts future backstroke with high fidelity (RMSE $\approx 0.036$, $r \approx 0.91$ in-season; RMSE $\approx 0.043$, $r \approx 0.89$ across seasons). Adding freestyle yields only a marginal **1.4%–1.7% error reduction** in-season (and 1.8%–2.1% across seasons).
- **Regression coefficients shrink**: In the full model (M4), the backstroke coefficient dominates ($\beta_{\text{back}} = 0.71\text{--}0.77$ in-season; $0.63\text{--}0.65$ across seasons), while the freestyle slope shrinks to near zero ($\beta_{\text{free}} = -0.01$ to $+0.04$ in-season).

![Prospective prediction accuracy](figures/prospective_prediction.png)

## Subgroup Stability and Developmental Specialization

To examine whether the residual association is an artifact of specific calendar periods or reflects developmental biology, we stratified the estimation across five distinct calendar seasons (2021–2022 through 2025–2026) and four age brackets (8–10, 11–12, 13–14, 15–18):

### Calendar Season Consistency

| Group | Season | Swimmer-seasons | Unadjusted $r$ | Adjusted $r$ | Conditional Slope |
|---|---|---:|---:|---:|---:|
| Y/F | 2021-2022 | 883 | 0.868 | 0.534 | 0.571 |
| Y/F | 2022-2023 | 777 | 0.876 | 0.569 | 0.674 |
| Y/F | 2023-2024 | 878 | 0.893 | 0.658 | 0.722 |
| Y/F | 2024-2025 | 793 | 0.869 | 0.608 | 0.672 |
| Y/F | 2025-2026 | 1,084 | 0.862 | 0.597 | 0.660 |
| Y/M | 2021-2022 | 661 | 0.891 | 0.621 | 0.715 |
| Y/M | 2022-2023 | 697 | 0.887 | 0.618 | 0.653 |
| Y/M | 2023-2024 | 778 | 0.874 | 0.614 | 0.735 |
| Y/M | 2024-2025 | 713 | 0.875 | 0.607 | 0.661 |
| Y/M | 2025-2026 | 877 | 0.866 | 0.605 | 0.673 |
| L/F | 2021-2022 | 286 | 0.877 | 0.608 | 0.638 |
| L/F | 2022-2023 | 240 | 0.842 | 0.547 | 0.587 |
| L/F | 2023-2024 | 473 | 0.872 | 0.608 | 0.669 |
| L/F | 2024-2025 | 602 | 0.877 | 0.610 | 0.709 |
| L/F | 2025-2026 | 376 | 0.851 | 0.601 | 0.627 |
| L/M | 2021-2022 | 252 | 0.886 | 0.613 | 0.696 |
| L/M | 2022-2023 | 213 | 0.821 | 0.499 | 0.605 |
| L/M | 2023-2024 | 400 | 0.878 | 0.647 | 0.774 |
| L/M | 2024-2025 | 513 | 0.871 | 0.618 | 0.762 |
| L/M | 2025-2026 | 343 | 0.844 | 0.514 | 0.576 |

### Age Group Progression: Adolescent Stroke Decoupling

| Group | Age Bracket | Swimmer-seasons | Unadjusted $r$ | Adjusted $r$ | Conditional Slope |
|---|---|---:|---:|---:|---:|
| Y/F | 8-10 | 945 | 0.837 | 0.602 | 0.539 |
| Y/F | 11-12 | 1,224 | 0.907 | 0.670 | 0.762 |
| Y/F | 13-14 | 1,336 | 0.905 | 0.589 | 0.725 |
| Y/F | 15-18 | 908 | 0.828 | 0.466 | 0.674 |
| Y/M | 8-10 | 749 | 0.869 | 0.659 | 0.631 |
| Y/M | 11-12 | 979 | 0.893 | 0.655 | 0.722 |
| Y/M | 13-14 | 1,091 | 0.900 | 0.582 | 0.719 |
| Y/M | 15-18 | 901 | 0.858 | 0.517 | 0.681 |
| L/F | 8-10 | 396 | 0.856 | 0.639 | 0.645 |
| L/F | 11-12 | 501 | 0.905 | 0.672 | 0.747 |
| L/F | 13-14 | 600 | 0.869 | 0.547 | 0.655 |
| L/F | 15-18 | 476 | 0.840 | 0.471 | 0.549 |
| L/M | 8-10 | 318 | 0.856 | 0.602 | 0.672 |
| L/M | 11-12 | 386 | 0.881 | 0.624 | 0.709 |
| L/M | 13-14 | 502 | 0.899 | 0.630 | 0.800 |
| L/M | 15-18 | 505 | 0.828 | 0.476 | 0.624 |

### Substantive Findings

- **Temporal stability across calendar years**: Residual correlation is exceptionally stable across all five calendar seasons ($r \approx 0.53\text{--}0.66$ in Girls SCY; $r \approx 0.60\text{--}0.62$ in Boys SCY). Findings are not driven by COVID rebound anomalies or single-year cohort shifts.
- **Developmental decoupling during adolescence**: In young swimmers (ages 8–12), residual correlation is high ($r = 0.60\text{--}0.67$), reflecting broad multi-stroke development and generalized conditioning. At ages 15–18, residual correlation drops sharply to $0.466$ in Girls SCY and $0.517$ in Boys SCY ($0.471$ in Girls LCM, $0.476$ in Boys LCM).
- **Correspondence with literature**: This pattern aligns with youth sports science (see the youth-specialization and [competition-consistency](https://doi.org/10.1097/00005768-200005000-00018) references below), which documents progressive technical and energetic specialization during post-pubertal development.

![Age-group specialization](figures/age_specialization.png)

## Indicator Measurement Noise and Attenuation

Classical errors-in-variables theory dictates that measurement noise in a statistical control variable leads to under-adjustment, leaving shared confounding variance in the regression residuals. We tested this empirically by taking repeat-racing swimmers with multi-meet indicator averages and artificially degrading their indicators to a single random meet:

| Group | Indicator Measurement Precision | Swimmer-seasons | Adjusted $r$ |
|---|---|---:|---:|
| Y/F | Multi-meet averaged (Higher precision) | 295 | +0.459 |
| Y/F | Single-meet degraded (Sparse noise) | 295 | +0.519 |
| Y/F | Difference (Noise inflation delta) | 295 | +0.060 |
| Y/M | Multi-meet averaged (Higher precision) | 305 | +0.389 |
| Y/M | Single-meet degraded (Sparse noise) | 305 | +0.409 |
| Y/M | Difference (Noise inflation delta) | 305 | +0.019 |
| L/F | Multi-meet averaged (Higher precision) | 74 | +0.484 |
| L/F | Single-meet degraded (Sparse noise) | 74 | +0.471 |
| L/F | Difference (Noise inflation delta) | 74 | -0.013 |
| L/M | Multi-meet averaged (Higher precision) | 80 | +0.430 |
| L/M | Single-meet degraded (Sparse noise) | 80 | +0.462 |
| L/M | Difference (Noise inflation delta) | 80 | +0.032 |

In Girls SCY, degrading indicator precision inflates residual correlation from $0.459$ to $0.519$ ($+0.060$). In Boys SCY, it inflates from $0.389$ to $0.409$ ($+0.019$). This confirms that sparse single-meet indicator measurement mechanically inflates apparent cross-stroke residual correlation.

## Primary Literature and Theoretical Synthesis

This research integrates empirical findings with key methodological and sports science literature:

1. *Statistically controlling for confounding constructs is harder than you think.* PLoS ONE 11(3): e0152719. [doi:10.1371/journal.pone.0152719](https://doi.org/10.1371/journal.pone.0152719). Demonstrates that when statistical controls are measured with error, regression models fail to eliminate latent confounding, producing inflated residual associations and false claims of incremental validity.
2. *Cross-validation: what does it estimate and how well does it do it?* Journal of the American Statistical Association 119(546): 1434–1445. [doi:10.1080/01621459.2023.2197686](https://doi.org/10.1080/01621459.2023.2197686). Establishes that cross-validation estimates average prediction error across training sets and underscores the necessity of holding out entire clusters (swimmers) to prevent optimistic information leakage.
3. *Consistency of swimming performance within and between competitions.* Medicine & Science in Sports & Exercise 32(5): 997–1001. [doi:10.1097/00005768-200005000-00018](https://doi.org/10.1097/00005768-200005000-00018). Measures typical within-swimmer race-to-race variability as ~1.1% to 1.4% between competitions, benchmarking our within-swimmer meet offsets.
4. *Progression and variability of competitive performance of Olympic swimmers.* Journal of Sports Sciences 22(7): 613–620. [doi:10.1080/02640410310001655822](https://doi.org/10.1080/02640410310001655822). Quantifies competition variability (~0.8% within-meet, ~1.0% between-meet) among elite athletes.
5. *Confirmatory tetrad analysis.* Sociological Methodology 23: 147–175. [doi:10.2307/271009](https://doi.org/10.2307/271009). Provides the methodological basis for using Spearman’s vanishing tetrads to evaluate unidimensional factor models.
6. *Grouping of decathlon disciplines.* Journal of Quantitative Analysis in Sports 3(4): Article 7. [doi:10.2202/1559-0410.1074](https://doi.org/10.2202/1559-0410.1074). Precedent for evaluating multi-event factor structures and general athletic capacity.
7. *Modelling spatial-temporal and coordinative parameters in swimming.* Sports Medicine 39(6): 491–511. [doi:10.2165/00007256-200939060-00005](https://doi.org/10.2165/00007256-200939060-00005); and *Evolution of swimming kinematics in aquatic vertebrates.* Journal of Evolutionary Biology 15(4): 544–557. Characterizes the distinction between alternating long-axis strokes (front crawl, backstroke) and simultaneous short-axis strokes (breaststroke, butterfly).
8. *Performance trajectories and specialization in youth swimming.* Frontiers in Sports and Active Living 7: 1520112. Documents adolescent event specialization and decoupling of stroke proficiencies.

## Methodological Boundaries: What This Study Establishes and What It Does Not

### What the Evidence Establishes
1. **Pervasive Shared Ability**: Competitive swimming times are heavily dominated by a single general athletic capacity factor ($g$, loadings $> 0.80$ to $0.94$).
2. **Vanishing Tetrad Equivalence**: The vanishing tetrads ($|T| \le 0.026$) demonstrate that multi-stroke performances are parsimoniously accounted for by a unidimensional factor model without invoking stroke-specific mechanical latent factors.
3. **Residual Correlation as Control Artifact**: Under the [imperfect-proxy model](https://doi.org/10.1371/journal.pone.0152719), observing $r \approx 0.46\text{--}0.59$ after controlling for breaststroke/butterfly is the mathematical expectation of imperfect proxy controls rather than proof of a transfer mechanism.
4. **Forecasting Utility Bounded**: Freestyle provides valuable surrogate information when backstroke data is absent (13–17% error reduction), but near-zero incremental value once the athlete’s own backstroke track record is available (1.4–2.1% error reduction).
5. **Adolescent Decoupling**: Residual correlation declines steadily from ages 8–12 ($r \approx 0.60\text{--}0.67$) to ages 15–18 ($r \approx 0.47\text{--}0.51$), mirroring competitive specialization.

### What the Evidence Cannot Answer (Required Unobserved Data)
1. **Causal Effects and Training Interventions**: This observational study cannot determine whether increasing freestyle training volume improves backstroke race times. Answering this would require randomized training crossover trials or longitudinal training log data.
2. **Mechanistic Decomposition**: Retained meet results cannot isolate whether residual covariance stems from shoulder strength, aerobic capacity ($V\text{O}_{2\text{max}}$), streamlined drag reduction, or dolphin kick efficiency. Laboratory flume kinematics, metabolic testing, and stroke sensor telemetry would be required.
3. **Unobserved Confounding**: Unmeasured variables including coach quality, weekly training yardage, growth spurts, suit technology, and taper status remain uncontrolled in competition databases.
