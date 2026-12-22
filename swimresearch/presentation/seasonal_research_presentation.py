"""A visual, plain-language talk for scientifically interested high schoolers.

All empirical figures use checked aggregate study outputs. Teaching examples
are explicitly illustrative. Advanced methods are confined to reference notes.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
import numpy as np
from pptx.dml.color import RGBColor
from reportlab.lib.colors import HexColor

INK = '#102C3C'
TEAL = '#087E83'
BLUE = '#426F9D'
RUST = '#AD603B'
MUTED = '#536774'
PAPER = '#F8F6F1'
PALE = '#E7EFEE'
GRAY = '#B6C3C8'
WHITE = '#FFFFFF'
STRATA = (('Y', 'F'), ('Y', 'M'), ('L', 'F'), ('L', 'M'))
GROUPS = ('Girls · 25-yard pools', 'Boys · 25-yard pools',
          'Girls · 50-meter pools', 'Boys · 50-meter pools')


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def get(rows, course, sex, **fields):
    return next(r for r in rows if r['course'] == course and r['sex'] == sex
                and all(r[k] == v for k, v in fields.items()))


def figure_style():
    plt.rcParams.update({
        'font.family': 'Lato', 'font.size': 15, 'text.color': INK,
        'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
        'axes.edgecolor': GRAY, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.spines.left': False,
        'figure.facecolor': PAPER, 'axes.facecolor': PAPER,
        'svg.fonttype': 'none',
    })


def save(fig, folder, name):
    for extension in ('png', 'svg', 'pdf'):
        fig.savefig(folder / f'{name}.{extension}', dpi=190, facecolor=PAPER)
    plt.close(fig)
    return folder / f'{name}.png'


def figures(source, output, results, decomposition, accuracy):
    folder = output / 'figures'
    folder.mkdir(exist_ok=True)
    figure_style()
    rendered = {}

    # Invented rank pairs, not observed swimmers. Labels and OLS lines use the
    # actual ranks plotted; do not relabel the study's log-score estimates as ranks.
    rng = np.random.default_rng(271)
    x = np.arange(1, 37, dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.1))
    for ax, target in zip(axes, (0, .65, 1)):
        if target == 1:
            y = x.copy()
        else:
            for attempt in range(100000):
                raw = rng.normal(size=len(x)) if target == 0 else x + rng.normal(0, 13, len(x))
                y = np.argsort(np.argsort(raw)).astype(float) + 1
                observed_r = np.corrcoef(x, y)[0, 1]
                if 0 <= observed_r - target < .004:
                    break
            else:
                raise ValueError('Could not construct the illustrative rank example')
        r = np.corrcoef(x, y)[0, 1]
        slope, intercept = np.polyfit(x, y, 1)
        ax.plot(x, slope*x+intercept, color=BLUE, linewidth=2, zorder=1)
        ax.scatter(x, y, s=42, c=TEAL, alpha=.85, linewidths=0)
        ax.set_title(f'r = {r:.2f}', fontsize=20, weight='bold', pad=18)
        ax.set_xlim(-1, 38); ax.set_ylim(-1, 38)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel('Freestyle performance rank →', fontsize=12, labelpad=10)
        ax.set_ylabel('Backstroke performance rank →', fontsize=12, labelpad=10)
        ax.spines[['left', 'bottom']].set_visible(True)
        ax.spines[['left', 'bottom']].set_color(GRAY)
    fig.subplots_adjust(left=.055, right=.99, bottom=.16, top=.83, wspace=.34)
    rendered['correlation_examples'] = save(fig, folder, 'correlation_examples')

    bins = np.load(output / 'calculations/same_swimmers_density.npz')
    stats = json.loads((output / 'calculations/same_swimmers_density.json').read_text())
    cmap = LinearSegmentedColormap.from_list('swimmers', ['#D5E8E5', '#79B5AF', TEAL, INK])
    norm = LogNorm(vmin=1, vmax=max(bins['before'].max(), bins['after'].max()))
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2), sharex=True, sharey=True)
    for ax, field, title, statistic in zip(
            axes, ('before', 'after'),
            ('Before using other strokes', 'After using breaststroke + butterfly'), stats):
        # Negation places faster scores to the right and up in both panels.
        counts = bins[field][::-1, ::-1]
        cloud = ax.pcolormesh(bins['edges'], bins['edges'],
                             np.ma.masked_less(counts.T, 1), cmap=cmap, norm=norm)
        ax.axhline(0, color=GRAY, linewidth=.6)
        ax.axvline(0, color=GRAY, linewidth=.6)
        ax.set_title(title, fontsize=16, pad=16)
        ax.text(.04, .95, f"r = {statistic['r']:.2f}", transform=ax.transAxes,
                fontsize=20, weight='bold', va='top')
        ax.set_xlim(-.20, .20); ax.set_ylim(-.20, .20)
        ax.set_xticks([-.15, 0, .15], ['Slower', 'Expected', 'Faster'])
        ax.set_yticks([-.15, 0, .15], ['Slower', 'Expected', 'Faster'])
        ax.tick_params(length=0, labelsize=12)
        ax.set_xlabel('Freestyle relative to expectation', fontsize=13, labelpad=10)
        ax.set_aspect('equal')
        ax.spines[['left', 'bottom']].set_visible(False)
    axes[0].set_ylabel('Backstroke relative to expectation', fontsize=13, labelpad=10)
    fig.subplots_adjust(left=.09, right=.86, top=.84, bottom=.18, wspace=.20)
    cax = fig.add_axes([.90, .22, .017, .52])
    bar = fig.colorbar(cloud, cax=cax)
    ticks = [v for v in (1, 5, 20, 50) if v <= norm.vmax]
    bar.set_ticks(ticks); bar.set_ticklabels([str(v) for v in ticks])
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=12, length=0)
    bar.set_label('Swimmers/square', fontsize=12, labelpad=12)
    rendered['same_swimmers'] = save(fig, folder, 'same_swimmers')

    fig, ax = plt.subplots(figsize=(8.5, 4.1))
    specs = ('unadjusted_same_sample', 'breast_control_only', 'fly_control_only', 'both_controls')
    vals = [float(get(decomposition, 'Y', 'F', cohort='both_indicators_eligible',
                      specification=spec)['adjusted_r']) for spec in specs]
    ax.barh(range(4), vals, height=.50, color=[GRAY, BLUE, BLUE, TEAL])
    for i, value in enumerate(vals):
        ax.text(value+.025, i, f'{value:.2f}', va='center', fontsize=20, weight='bold')
    ax.set_yticks(range(4), ['Neither other stroke', 'Breaststroke only',
                           'Butterfly only', 'Both other strokes'], fontsize=16)
    ax.invert_yaxis(); ax.set_xlim(0, 1.04)
    ax.set_xticks([0, .25, .50, .75, 1]); ax.tick_params(length=0)
    ax.set_xlabel('Freestyle–backstroke correlation, r', fontsize=15, labelpad=12)
    ax.grid(axis='x', color='#E1E4E1', linewidth=.7)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=.30, right=.96, bottom=.23, top=.96)
    rendered['same_cohort_controls'] = save(fig, folder, 'same_cohort_controls')

    fig, ax = plt.subplots(figsize=(11.7, 4.3))
    for i, (course, sex) in enumerate(STRATA):
        for rule, offset, color in (
                ('season_any_indicator', -.14, BLUE), ('season_both_indicators', .14, TEAL)):
            row = get(results, course, sex, rule=rule)
            value, low, high = (float(row[k]) for k in ('adjusted_r', 'ci_low', 'ci_high'))
            ax.errorbar(value, i+offset, xerr=[[value-low], [high-value]],
                        fmt='o', color=color, markersize=9, capsize=4, linewidth=2)
            ax.text(.82 if offset < 0 else .94, i+offset, f'{value:.2f}',
                    color=color, fontsize=17, weight='bold', va='center', ha='center')
    ax.set_yticks(range(4), GROUPS, fontsize=15)
    ax.set_ylim(3.55, -.6); ax.set_xlim(0, 1.02)
    ax.set_xticks([0, .25, .50, .75, 1]); ax.tick_params(length=0)
    ax.set_xlabel('Freestyle–backstroke correlation after accounting for other strokes', fontsize=14, labelpad=12)
    ax.grid(axis='x', color='#E1E4E1', linewidth=.7); ax.set_axisbelow(True)
    ax.text(.82, -.48, '≥1 stroke', ha='center', fontsize=12, color=BLUE)
    ax.text(.94, -.48, 'Both', ha='center', fontsize=12, color=TEAL)
    fig.subplots_adjust(left=.25, right=.98, bottom=.21, top=.98)
    rendered['four_groups'] = save(fig, folder, 'four_groups')

    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    reduction = []
    for i, (course, sex) in enumerate(STRATA):
        row = get(accuracy, course, sex, group='all')
        fraction = float(row['rmse_reduction_fraction'])
        reduction.append(100*fraction)
        new = 100*(1-fraction)
        ax.barh(i-.16, 100, height=.27, color=GRAY)
        ax.barh(i+.16, new, height=.27, color=TEAL)
        ax.text(102, i-.16, '100', va='center', fontsize=16, color=MUTED)
        ax.text(new+2, i+.16, f'{new:.0f}', va='center', fontsize=18, color=TEAL, weight='bold')
    ax.set_yticks(range(4), GROUPS, fontsize=15)
    ax.invert_yaxis(); ax.set_xlim(0, 112)
    ax.set_xticks([0, 25, 50, 75, 100]); ax.tick_params(length=0)
    ax.set_xlabel('Prediction error index · lower is better', fontsize=15, labelpad=12)
    ax.grid(axis='x', color='#E1E4E1', linewidth=.7); ax.set_axisbelow(True)
    fig.subplots_adjust(left=.27, right=.98, bottom=.22, top=.96)
    rendered['prediction_error'] = save(fig, folder, 'prediction_error')
    return rendered, reduction


def build_slides(d, source: Path, output: Path):
    d.match_pdf_text = True
    results = read(source / 'results.csv')
    decomposition = read(source / 'cohort_decomposition.csv')
    accuracy = read(source / 'prediction_accuracy.csv')
    narrow = read(source / 'narrow_comparison.csv')
    summary = json.loads((source / 'summary.json').read_text())
    evidence_path = output / 'calculations/evidence_verification.json'
    if not evidence_path.exists():
        raise ValueError('First run seasonal_presentation_evidence.py using .venv-chromix.')
    evidence = json.loads(evidence_path.read_text())
    assert evidence['source_sha256'] == summary['source_sha256']
    for name, expected in evidence['input_files_sha256'].items():
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == expected, name
    figs, reductions = figures(source, output, results, decomposition, accuracy)
    primary = [get(results, c, s, rule='season_any_indicator') for c, s in STRATA]
    total_races = sum(int(r['race_observations']) for r in primary)
    total_units = sum(int(r['swimmer_seasons']) for r in primary)

    def text(x, y, w, h, content, size=24, color=INK, bold=False):
        d.text(x, y, w, h, content, size=size, color=color, bold=bold)

    def slide(title, subtitle, notes, minutes=1.0, section=None, dark=False, appendix=False):
        if d.notes:
            d.pdf.showPage()
        d.slide = d.prs.slides.add_slide(d.prs.slide_layouts[6])
        color = INK if dark else PAPER
        d.slide.background.fill.solid()
        d.slide.background.fill.fore_color.rgb = RGBColor.from_string(color[1:])
        d.pdf.setFillColor(HexColor(color))
        d.pdf.rect(0, 0, 960, 540, fill=1, stroke=0)
        number = len(d.notes) + 1
        d.notes.append(dict(slide=number, title=title, minutes=minutes, appendix=appendix, notes=notes))
        d.slide.notes_slide.notes_text_frame.text = notes
        text(.70, .43, 11.95, .68, title, 30, WHITE if dark else INK, True)
        if subtitle:
            text(.70, 1.20, 11.95, .58, subtitle, 18, '#C2DAD8' if dark else MUTED)
        # Page numbers only: no section footer or decorative footer line.
        text(12.22, 7.10, .42, .25, f'{number:02}', 11, '#C2DAD8' if dark else MUTED)

    slide('Freestyle and backstroke', '',
          'The question is whether stronger freestyle performance predicts stronger backstroke after accounting '
          'for available breaststroke and butterfly performance. This observational study estimates a remaining '
          'association; it does not measure the effect of changing training. All numbers use the existing frozen '
          'Illinois study. The main presentation has one cover and nine content slides; references are separate.',
          .6, dark=True)
    text(.85, 2.30, 11.6, 1.65,
         'Does stronger freestyle performance predict\nstronger backstroke performance after\naccounting for general swimming ability?', 31, WHITE, True)
    text(.88, 5.36, 11.4, .55, 'Illinois swimming results · 2021–2026', 21, '#C2DAD8')

    slide('Research question', '',
          'Fast swimmers tend to perform well in multiple strokes. Fitness, training, growth and experience '
          'can contribute to both freestyle and backstroke. The diagram represents possible influences, not '
          'directly measured mechanisms. We use breaststroke and butterfly as imperfect skill indicators. '
          'Freestyle and backstroke never enter the skill controls themselves. An average of all four strokes '
          'would include both outcomes and make this adjustment circular.', 1.0)
    d.rect(3.86, 1.82, 5.60, 1.45, PALE)
    text(4.08, 2.03, 5.15, .66, 'Fitness, training, growth, experience', 22, TEAL, True)
    text(4.08, 2.72, 5.15, .42, 'Shared stroke skills may also contribute', 18, MUTED)
    for x, label in ((1.20, 'Freestyle performance'), (7.15, 'Backstroke performance')):
        d.rect(x, 3.88, 4.95, 1.12, WHITE)
        text(x+.22, 4.21, 4.5, .65, label, 24, INK, True)
    d.line(5.10, 3.34, 3.67, 3.77, TEAL, 2)
    d.line(8.20, 3.34, 9.62, 3.77, TEAL, 2)
    text(.88, 5.63, 11.5, .90,
         'Skill indicators: breaststroke and butterfly.\nFreestyle and backstroke are excluded from the skill controls.', 22, MUTED)

    slide('Data', '',
          f'The broad primary analysis retains {total_races:,} supporting race observations and {total_units:,} '
          'swimmer-season-course records. The display abbreviates these as 67k race records and 11k used records, '
          'truncated to thousands as requested in the final count annotation. These are analytical records, '
          'not unique people. One person may recur across seasons '
          'and courses. Exact stratum counts and unique swimmers are in the references. Seasons run September '
          '1 through August 31, 2021–22 to 2025–26. The first window lacks its opening September. Recorded '
          'ages are 8–19. Valid 100 freestyle and backstroke, plus at least one same-season breaststroke or '
          'butterfly result, are required. Same sex and course are kept separate. No personal-best requirement '
          'is imposed. Frozen official Illinois results and eligible frozen Swimcloud records are used.', 1.0)
    text(.85, 1.82, 5.6, .95, '67k', 54, TEAL, True)
    text(.88, 2.92, 5.4, .65, 'race records', 27, INK, True)
    text(7.05, 1.82, 5.5, .95, '11k', 54, TEAL, True)
    text(7.08, 2.92, 5.35, .65, 'used records', 27, INK, True)
    d.line(6.60, 1.92, 6.60, 3.73, '#D5DCDA', 1)
    text(.88, 4.02, 11.55, .84,
         'Same season: 100 freestyle + 100 backstroke\nAt least one of 100 breaststroke or 100 butterfly', 24, INK)
    text(.88, 5.24, 11.55, 1.1,
         'Season: September–August · ages 8–19\nGirls and boys analyzed separately; 25-yard and 50-meter pools kept separate.\nRepeated races are combined; records are not independent swimmers.', 19, MUTED)

    slide('Seasonal records', '',
          'This is an invented example, not an actual participant. Races for the same linked swimmer, season, '
          'sex and course may occur at different meets. Age, timing, rounds and meet offsets are handled before '
          'aggregation. Rounds are averaged within a meet, then meets receive equal weight within each stroke '
          'and season. These are typical seasonal log scores, not personal bests. Missing butterfly remains '
          'missing; breaststroke is the available skill indicator. All repeated seasons of a swimmer and '
          'shared meets are respected in the crossed bootstrap uncertainty estimates.', 1.0)
    text(.88, 1.42, 11.4, .38, 'Example', 17, MUTED)
    for x, date, races in (
            (.85, 'JANUARY MEET', 'Freestyle   60.0 s\nBackstroke  67.0 s'),
            (4.90, 'MARCH MEET', 'Freestyle   59.0 s\nBreaststroke  76.0 s'),
            (8.95, 'JUNE MEET', 'Backstroke  65.0 s\nBreaststroke  75.0 s')):
        d.rect(x, 2.05, 3.55, 1.85, WHITE)
        text(x+.18, 2.26, 3.18, .36, date, 15, TEAL, True)
        text(x+.18, 2.90, 3.18, .85, races, 21)
    d.line(2.64, 4.05, 10.69, 4.05, GRAY, 2)
    d.line(6.66, 4.05, 6.66, 4.45, GRAY, 2)
    text(.88, 4.76, 11.6, .70, 'Seasonal scores: freestyle, backstroke and breaststroke', 24, INK, True)
    text(.88, 5.73, 11.6, .92,
         'Average rounds within meets, then average meets.\nUse available other strokes; do not infer missing strokes from free or back.', 21, MUTED)

    slide('Adjustment', '',
          'Race log times are adjusted using smooth age-by-season curves, season timing, age-by-timing and '
          'race round. Meet offsets use within-swimmer-season contrasts with shrinkage for weakly supported '
          'meets. Seasonal free and back scores are each regressed on available breast and/or fly scores and '
          'background terms, separately for breast-only, fly-only and both patterns. Their residuals are then '
          'correlated with equal analytical-record weight. No free/back score is used to construct the ability '
          'controls. The seconds table is an invented explanation of a residual, not actual fitted predictions '
          'or a conversion of the study coefficients into seconds.', 1.3)
    for x, label, detail in (
            (.85, 'Age and timing', 'Age, season timing\nand race round'),
            (4.90, 'Meet differences', 'Repeat participants\nlink meet conditions'),
            (8.95, 'Other strokes', 'Breaststroke and/or\nbutterfly scores')):
        text(x, 1.70, 3.50, .65, label, 23, INK, True)
        text(x, 2.51, 3.50, .95, detail, 21, MUTED)
    text(.91, 3.91, 11.4, .43, 'Example: observed performance relative to expectation', 19, MUTED)
    d.table(.91, 4.54, [3.0, 3.0, 2.6, 2.6],
            ['Stroke', 'Expected', 'Observed', 'Difference'],
            [['Freestyle', '60 seconds', '58 seconds', '2 s faster'],
             ['Backstroke', '66 seconds', '64 seconds', '2 s faster']], row_h=.65, size=20)

    slide('Correlation',
          'r describes the straight-line relationship between two measurements.',
          'The three charts are invented rank pairs, not empirical study results. Higher ranks mean better '
          'performance in this teaching example. Both axes are explicitly labeled on every panel and blue '
          'lines are ordinary least-squares fits to the displayed ranks. The r labels are calculated from '
          'those pairs. Positive r means the measures tend to increase together. r is not a percentage '
          'accuracy, speed improvement or causal effect. The empirical seasonal results use residual '
          'log-time scores, not the illustrative ranks.', 1.0)
    d.image(figs['correlation_examples'], .70, 1.95, 11.93, 4.14)
    text(.88, 6.32, 11.6, .55,
         'Example ranks · higher = better performance · blue = linear regression', 18, MUTED)

    n_both = int(get(decomposition, 'Y', 'F', cohort='both_indicators_eligible',
                     specification='both_controls')['n_units'])
    slide('Breaststroke and butterfly adjustment',
          f'Girls · 25-yard pools · the same {n_both:,} used records in both panels',
          'These are actual aggregate data. The fixed cohort has both indicators. Both panels already '
          'account for age, timing and meet differences. Correlation falls from .879 to .464 when breast '
          'and fly are included. The square counts count swimmer-season-course records, so the requested '
          'Swimmers/square label is shorthand, not unique people. Both panels have identical binning, axes '
          'and color scale. The display omits 68 extreme records before adjustment and none after; all '
          '1,446 records enter the reported correlations. This result does not isolate training or a mechanism.', 1.3)
    d.image(figs['same_swimmers'], .65, 1.92, 12.00, 4.28)
    text(.87, 6.35, 11.6, .53,
         'Darker squares contain more records; r includes 68 records outside the left plot.', 17, MUTED)

    slide('Skill controls',
          f'Girls · 25-yard pools · fixed sample of {n_both:,} used records',
          'The participants stay fixed while the controls change: neither .88, breast only .67, fly only '
          '.55, both .46. Background and meet adjustments are included throughout. This separates the '
          'information change from the sample change. No separate uncertainty estimates for these '
          'differences were calculated. Butterfly reduces the association more here; this does not '
          'identify the physiological reason. Other strokes are imperfect performance proxies.', 1.1)
    d.image(figs['same_cohort_controls'], .70, 1.92, 8.15, 4.34)
    text(9.12, 2.35, 3.32, .68, 'Controls exclude\nfreestyle and backstroke.', 19, INK, True)
    text(9.12, 3.50, 3.32, 1.15,
         'Breaststroke and butterfly\nprovide an incomplete\nmeasure of general ability.', 19, MUTED)
    text(9.12, 5.03, 3.32, 1.15,
         'This comparison keeps\nthe included records\nconstant.', 19, MUTED)

    slide('Prediction validation', '',
          'Whole swimmers are divided into five folds, with all their seasons together. Four folds train '
          'and one tests, rotating the held-out fold. Preprocessing, including age and meet adjustment, '
          'is refitted on training swimmers. Baseline estimates use other strokes and background; the '
          'augmented estimate adds freestyle. This validates same-season adjusted-score estimation for '
          'held-out swimmers in shared meet/season environments, not future times or new meets. Saved '
          'prediction_accuracy.csv gives relative RMSE reductions of about 19–21%, from a single partition '
          'without uncertainty intervals. The user requested deletion of the separate prediction-error '
          'slide and its index chart; those are omitted from this deck.', 1.1)
    text(.90, 1.72, 11.4, .53, 'Five folds; all records from each swimmer stay together.', 24, INK, True)
    for i in range(5):
        x = .92 + i*2.45
        d.rect(x, 2.77, 2.12, .91, TEAL if i == 4 else '#DCE5E2')
        text(x+.13, 3.05, 1.87, .44, 'Test group' if i == 4 else 'Build group', 20,
             WHITE if i == 4 else INK, True)
    text(.90, 4.05, 11.4, .53, 'Compare estimates for the held-out swimmers.', 24, INK, True)
    text(1.15, 4.91, 5.1, .9, 'Other strokes\n+ age, timing and meet terms', 22, MUTED)
    text(7.03, 4.91, 5.1, .9, 'The same information\n+ freestyle', 22, TEAL, True)
    text(.90, 6.24, 11.5, .56, 'Same-season estimation; future races and new meets are not validated.', 19, MUTED)

    slide('Results and limitations', '',
          'Broad estimates come from season_any_indicator in results.csv. The narrow comparison uses '
          'the log_time rows of narrow_comparison.csv so both columns use log-time metrics; the narrow '
          'peer-group residualization still differs. Confidence procedures also differ: broad intervals '
          'are 400 crossed swimmer/meet bootstrap refits; narrow intervals use the saved clustered '
          'small-meet correction. Numbers are copied without recomputing or choosing favorable results. '
          'Broad-versus-narrow differences reflect sample selection, available skill information, '
          'timing and normalization, not sample size alone. The larger sample supports a positive '
          'conditional association, with about .58–.61 across strata. Other strokes incompletely measure '
          'general ability; race-day fatigue/fitness and selection remain. These intervals exclude '
          'some systematic errors. Neither column establishes a training effect.', 1.4)
    comparison = []
    short_groups = ('Girls · 25 yd', 'Boys · 25 yd', 'Girls · 50 m', 'Boys · 50 m')
    for (course, sex), group, broad in zip(STRATA, short_groups, primary):
        old = get(narrow, course, sex, metric='log_time')
        comparison.append([group, f"{float(broad['adjusted_r']):.2f}",
                           f"{float(broad['ci_low']):.2f}–{float(broad['ci_high']):.2f}",
                           f"{float(old['adjusted_r']):.2f}",
                           f"{float(old['ci_low']):.2f}–{float(old['ci_high']):.2f}"])
    d.table(.85, 1.55, [2.4, 2.0, 2.4, 2.4, 2.4],
            ['Group', 'Seasonal r', '95% interval', 'Same-meet r', '95% interval'],
            comparison, row_h=.53, size=17)
    text(.89, 4.48, 11.55, .88,
         'Seasonal: free + back + at least one skill stroke, across meets.\nSame-meet: all four strokes at one meet; normalization and intervals differ.', 19, MUTED)
    text(.89, 5.70, 11.55, 1.04,
         'A positive relationship remains in the larger sample. Its size depends on the controls and selection.\nOther strokes only partly measure ability; different race days add measurement error.\nLinked records select the sample. These results do not establish a training effect.', 19, INK)

    # Reference slides are intentionally separate from the fifteen-minute talk.
    slide('Reference: sample counts',
          'Swimmer-season counts are not counts of distinct people.',
          "Use this slide if someone asks about sample size. The primary analysis requires free and back plus "
          "at least one of breast or fly in the same season. Unique swimmers can recur across years and can appear "
          "in both pool-length analyses. Do not add unique-swimmer counts across rows as if they were different "
          "people. Race counts include the other strokes. The five seasonal windows are not a complete census, "
          "and the first starts in October in the available source. No lifetime-best or personal-best eligibility "
          "rule is used. Swimmers with no other-stroke result are excluded from the primary adjusted analysis.",
          section='Optional reference', appendix=True)
    rows = []
    for (c, s), group, row in zip(STRATA, GROUPS, primary):
        both = get(results, c, s, rule='season_both_indicators')
        rows.append([group, f"{int(row['race_observations']):,}",
                     f"{int(row['swimmer_seasons']):,}", f"{int(row['unique_swimmers']):,}",
                     f"{int(both['swimmer_seasons']):,}"])
    d.table(.85, 2.22, [3.5, 1.7, 2.1, 2.0, 2.3],
            ['Group', 'Races', 'Seasons: ≥1', 'Swimmers: ≥1', 'Seasons: both'],
            rows, row_h=.67, size=15)
    text(.90, 6.05, 11.6, .68, 'Ages 8–19 · valid 100-distance races · linked identity · same season and pool length', 18, MUTED)

    slide('Reference: sensitivity analyses',
          'These comparisons change both the available records and what is being measured.',
          "These are existing checks from the frozen study, not newly chosen favorable analyses. The closer-date "
          "rule requires the typical dates across the available strokes to be within 30 days. Repeat-meet rules "
          "require at least two meets for each observed stroke. Those rules select different participants, so "
          "we cannot read differences as an experiment showing that timing or repeated measurement caused a change. "
          "The seasonal-best rule uses the fastest valid mark in that season within the same eligible cohort. "
          "Meet-correction alternatives check how much that modeling choice matters. The full report has uncertainty "
          "intervals and counts. Positive association is robust to these particular checks, but that does not remove "
          "every measurement, selection or model limitation.",
          section='Optional reference', appendix=True)
    checks = [('Primary: ≥1 other stroke', 'season_any_indicator'),
              ('Both other strokes', 'season_both_indicators'),
              ('Dates within 30 days', 'season_close_dates_30d'),
              ('Repeated meets', 'season_repeated_meets'),
              ('Seasonal best times', 'season_bests'),
              ('No meet correction', 'season_no_meet_correction')]
    table = [[label]+[f"{float(get(results,c,s,rule=rule)['adjusted_r']):.2f}"
                      for c,s in STRATA] for label, rule in checks]
    d.table(.85, 2.16, [4.1, 1.85, 1.85, 1.85, 1.85],
            ['Comparison', 'Girls · yd', 'Boys · yd', 'Girls · m', 'Boys · m'],
            table, row_h=.50, size=16)

    slide('Reference: statistical methods',
          'Technical details for questions; not required for the main talk.',
          "Scores start with log race times, which make time differences relative rather than absolute. The race "
          "model uses smooth recorded-age curves by season, season timing, age-by-timing and race round. Meet offsets "
          "come from within-swimmer-season contrasts and weak offsets are pulled toward zero. Normalized races are "
          "averaged equally within each meet, then equally across meets. Free and back are each fitted on the "
          "available other-stroke scores and background terms, separately for breast-only, fly-only and both patterns. "
          "The leftover scores are correlated with equal swimmer-season weight. Intervals use 400 crossed swimmer/meet "
          "bootstrap refits. Prediction uses five whole-swimmer folds, with preprocessing refitted within each fold. "
          "Its error is root mean square error in log-score units. Relative reduction compares error with "
          "the group’s baseline error. This is not error in raw seconds. Prediction uncertainty and new-meet "
          "generalization were not evaluated.",
          section='Optional reference', appendix=True)
    for y, heading, detail in (
            (2.02, 'Seasonal score', 'Adjust race times, average rounds within meets, then average meets.'),
            (3.13, 'Remaining association', 'Compare the parts of free and back not explained by available other strokes.'),
            (4.24, 'Uncertainty', 'Repeatedly refit while accounting for shared swimmers and meets.'),
            (5.35, 'Prediction error', 'Square each miss, average those values, then take the square root.')):
        text(.89, y, 11.5, .43, heading, 23, TEAL, True)
        text(.89, y+.47, 11.5, .67, detail, 19, MUTED)

    slide('Reference: evidence files',
          'Every empirical figure traces to frozen inputs or checked aggregate outputs.',
          "The main talk uses results.csv, cohort_decomposition.csv and prediction_accuracy.csv. The saved "
          "reproduction record verifies the six primary numerical outputs, including the 400-draw intervals. "
          "The earlier evidence verification independently recomputed point estimates, the same-cohort comparisons and five-fold "
          "held-out prediction, and checked them against their saved values. The two density panels contain "
          "aggregate bin counts from the same Girls SCY all-four-stroke cohort; no identities are exported. The "
          "teaching scatterplots and swimmer timeline are invented and visibly labeled. We deliberately removed "
          "the old claims that descriptive correlation-product checks prove one biological factor, that age "
          "differences prove individual specialization, and that the extension’s fitted errors establish unseen "
          "future prediction. Those older outputs remain preserved; the presentation does not repeat those claims.",
          section='Optional reference', appendix=True)
    for y, heading, detail in (
            (2.03, 'Measured results', 'Frozen seasonal study; point estimates and held-out prediction rechecked.'),
            (3.14, 'Examples', 'Invented swimmer and scatterplots are labeled; they are not research evidence.'),
            (4.25, 'Claims kept within the evidence', 'No proven biological mechanism, training benefit, or future-race accuracy.'),
            (5.36, 'Traceable files', 'Presentation README and calculations/evidence_verification.json list provenance.')):
        text(.89, y, 11.5, .44, heading, 23, TEAL, True)
        text(.89, y+.48, 11.5, .72, detail, 19, MUTED)


    main_count = sum(not item['appendix'] for item in d.notes)
    reference_count = sum(item['appendix'] for item in d.notes)
    assert main_count == 10, f'Expected cover + 9 content slides, got {main_count}'
    d.prs.core_properties.title = 'Freestyle and backstroke'
    d.prs.core_properties.subject = 'Seasonal Illinois swimming study'
    minutes = d.finish()
    (output / 'README.md').write_text(
        '# Freestyle and backstroke presentation\n\n'
        f'One cover + nine content slides, approximately {minutes:.1f} minutes; '
        f'{reference_count} optional reference slides follow. PDF and editable PowerPoint match.\n\n'
        'The October 3 annotation revision removes the duplicate four-group forest slide, '
        'the prediction-error index slide, the cover bars, section footers, marked subtitles '
        'and slogan bands. Titles are plain labels. Adjustment examples and results/limitations '
        'are combined to fit the slide limit. Correlation teaching charts show invented rank pairs '
        'and fitted regression lines, with both axes labeled on every panel. '
        'The empirical density charts retain the original log-score data and use the requested '
        'Swimmers/square label; the counted units are swimmer-season-course records, not distinct people.\n\n'
        'Counts in the main deck are abbreviated as 67k race records and 11k used records '
        '(67,818 races and 11,839 analytical records). Used records can repeat people across '
        'seasons and courses; references and notes retain exact definitions and counts. '
        'Both labels truncate to thousands. The final annotation requesting 11k used records '
        'takes precedence over the preceding 12k annotation.\n\n'
        '## Outputs and preservation\n\n'
        'swimming_research.pdf and swimming_research.pptx are the current slides. '
        'speaker_notes.md and embedded PowerPoint notes explain the methods and limits; '
        'slide_outline.json defines slide order. presenter_guide.md supports rehearsal. '
        'The previous deck, notes and generator are preserved in '
        'revisions/before_2026_10_03_annotations/ with a SHA-256 inventory. '
        'Scientific outputs, frozen data and collector state are unchanged.\n\n'
        '## Rebuild\n\n'
        'From the project root:\n\n'
        '    python -m swimresearch.presentation.build_research_presentation --analysis-dir output/illinois_snapshot_2026_10_02_213328 --seasonal\n\n'
        'The build verifies the existing evidence input hashes before drawing empirical charts. '
        'calculations/evidence_verification.json records the earlier frozen-data recomputation '
        'of seasonal estimates, fixed-cohort controls and swimmer-fold prediction. '
        'No numerical analysis or bootstrap is rerun for this presentation edit. '
        'Saved 400-draw seasonal intervals and the clustered narrow intervals are preserved.\n\n'
        '## Interpretation\n\n'
        'The results table uses the narrow log_time metric alongside broad log-score '
        'correlations. Their normalization, included cohorts and interval methods differ; '
        'the table is not a controlled test of sample-size effects. The skill controls '
        'exclude freestyle and backstroke. Other strokes imperfectly capture general ability, '
        'seasonal matching adds timing variation, and selection remains. '
        'Same-season prediction validation does not establish future-race accuracy or '
        'a benefit from changing training. Density figures use equal scales; correlations '
        'include all records even where extreme values lie outside the display.\n')
    (output / 'presenter_guide.md').write_text(PRESENTER_GUIDE)
    print(f'Built cover + 9 content slides + {reference_count} references, {minutes:.1f} minutes.')


PRESENTER_GUIDE = """# Presenter guide

The main talk ends on slide 10: one cover and nine content slides. Slides 11–14
are references for questions. Keep technical details in the embedded notes.

1. Introduce the conditional freestyle–backstroke question (slides 1–2).
2. Explain eligibility and the repeated-record counts (slide 3). The rounded
   11k used records abbreviate 11,839 swimmer-season-course units, not 11k people.
3. Use the invented timeline and seconds table to explain aggregation and
   residuals (slides 4–5). Real models use adjusted log-time scores.
4. Explain the invented performance ranks and blue regression lines (slide 6).
   These rank examples teach correlation; the empirical analysis uses log scores.
5. Compare the two density panels (slide 7): identical records and scales,
   different skill information. Swimmers/square is shorthand for records per bin.
6. Read the fixed-cohort controls (slide 8). Changes in r do not establish a
   biological mechanism; uncertainty for these differences was not calculated.
7. Explain whole-swimmer folds and the same-season prediction task (slide 9).
   No separate prediction-error chart is included. Saved RMSE reductions are
   about 19–21% for one partition, without uncertainty intervals, not seconds
   saved, future forecasts or percent accuracy.
8. Read the broad and same-meet estimates with intervals (slide 10). These
   differ in cohort, controls, normalization and uncertainty method. Discuss
   imperfect skill measurement, different race days and selected linked records.

Do not say that the adjustment removes all general ability, that repeated races
are independent swimmers, or that association establishes training transfer.
The larger seasonal sample supports a positive association in the frozen data;
its size depends on the available controls and included records. Intervals do
not account for all measurement, linkage, selection or modeling errors.

Freestyle and backstroke never construct their own skill controls. Using the
average percentile of all four strokes would introduce the target pair into
the control and change the question through a circular adjustment.

The presentation build checks saved evidence hashes. Numerical results, frozen
data and scraper state are unchanged by this revision. The previous deck and
source remain in revisions/before_2026_10_03_annotations/.
"""
