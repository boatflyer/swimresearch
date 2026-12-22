"""Add frozen study evidence directly to the user's edited PowerPoint.

The saved user deck is the base, not the earlier slide generator. Existing
slides, images, colors and wording are preserved except documented factual
corrections and substantive method/result additions. No analysis is rewritten.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import html
import io
import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_FILL_TYPE
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.util import Inches, Pt
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

INK = '102C3C'
MUTED = '536774'
PAPER = 'F8F6F1'
TEAL = '087E83'
WHITE = 'FFFFFF'
STRATA = (('Y', 'F'), ('Y', 'M'), ('L', 'F'), ('L', 'M'))
GROUPS = ('Girls, 25 yd', 'Boys, 25 yd', 'Girls, 50 m', 'Boys, 50 m')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def format_p(value):
    coefficient, exponent = f'{value:.1e}'.split('e')
    superscript = str(int(exponent)).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))
    return f'{coefficient} × 10{superscript}'


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def row(rows, course, sex, **criteria):
    return next(r for r in rows if r['course'] == course and r['sex'] == sex
                and all(r[k] == v for k, v in criteria.items()))


def replace_text(shape, content, size=None):
    """Retain the user's run and paragraph formatting when changing content."""
    frame = shape.text_frame
    old = frame.paragraphs[0]
    paragraph_style = copy.deepcopy(old._p.pPr)
    run_style = copy.deepcopy(old.runs[0]._r.rPr) if old.runs else None
    frame.clear()
    for i, line in enumerate(content.split('\n')):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        if p._p.pPr is not None:
            p._p.remove(p._p.pPr)
        if paragraph_style is not None:
            p._p.insert(0, copy.deepcopy(paragraph_style))
        run = p.add_run()
        if run_style is not None:
            run._r.insert(0, copy.deepcopy(run_style))
        run.text = line
        if size is not None:
            run.font.size = Pt(size)
    # Added content must fit its box; do not hide excess by shrinking fonts.
    frame.auto_size = None


def text(slide, x, y, w, h, content, size=14, color=INK, bold=False):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    for i, line in enumerate(content.split('\n')):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.line_spacing = 1.18
        p.space_after = Pt(0)
        run = p.add_run()
        run.text = line
        run.font.name = 'Lato'
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = RGBColor.from_string(color)
    return shape


def rect(slide, x, y, w, h, color):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = RGBColor.from_string(color)
    sh.line.fill.background()


def table(slide, x, y, widths, headings, values, size=12, row_h=.43):
    for i, cells in enumerate([headings] + values):
        yy = y + i*row_h
        rect(slide, x, yy, sum(widths), row_h, INK if i == 0 else 'EDF3F5' if i % 2 else WHITE)
        xx = x
        for width, cell in zip(widths, cells):
            text(slide, xx+.08, yy+.065, width-.16, row_h-.08, str(cell), size,
                 WHITE if i == 0 else INK, i == 0)
            xx += width


def add_slide(prs, title):
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    # Google Slides exports do not use the standard blank-layout numbering.
    for shape in list(sl.shapes):
        shape._element.getparent().remove(shape._element)
    sl.background.fill.solid()
    sl.background.fill.fore_color.rgb = RGBColor.from_string(PAPER)
    text(sl, .53, .32, 8.96, .51, title, 23, bold=True)
    text(sl, 9.17, 5.33, .32, .19, '00', 8, MUTED)
    return sl


def render_pdf(prs, path):
    """Draw this deck's rectangles, text, images and connectors from its shapes.

    This is a local vector/PDF export, not a PowerPoint/LibreOffice conversion.
    Raise on unsupported shapes or overflowing text rather than omitting them.
    """
    font_dir = Path('/usr/share/fonts/truetype/lato')
    for name, file in [('Lato', 'Lato-Regular.ttf'), ('Lato-Bold', 'Lato-Bold.ttf')]:
        pdfmetrics.registerFont(TTFont(name, str(font_dir/file)))
    width, height = prs.slide_width/12700, prs.slide_height/12700
    canvas = Canvas(str(path), pagesize=(width, height))
    canvas.setTitle('Freestyle and backstroke')
    canvas.setAuthor('Illinois swimming research')
    shape_counts = {}
    for slide_index, sl in enumerate(prs.slides, 1):
        bg = str(sl.background.fill.fore_color.rgb)
        canvas.setFillColor(HexColor('#'+bg))
        canvas.rect(0, 0, width, height, fill=1, stroke=0)
        for sh in sl.shapes:
            kind = sh.shape_type
            shape_counts[str(kind)] = shape_counts.get(str(kind), 0) + 1
            x, y, w, h = (getattr(sh, k)/12700 for k in ('left', 'top', 'width', 'height'))
            if kind == MSO_SHAPE_TYPE.PICTURE:
                im = Image.open(io.BytesIO(sh.image.blob))
                if any((sh.crop_left, sh.crop_right, sh.crop_top, sh.crop_bottom)):
                    iw, ih = im.size
                    im = im.crop((iw*sh.crop_left, ih*sh.crop_top,
                                  iw*(1-sh.crop_right), ih*(1-sh.crop_bottom)))
                canvas.drawImage(ImageReader(im), x, height-y-h, w, h, mask='auto')
            elif kind == MSO_SHAPE_TYPE.LINE:
                canvas.setStrokeColor(HexColor('#'+str(sh.line.color.rgb)))
                canvas.setLineWidth(sh.line.width.pt if sh.line.width else 1)
                canvas.line(sh.begin_x/12700, height-sh.begin_y/12700,
                            sh.end_x/12700, height-sh.end_y/12700)
            elif kind in (MSO_SHAPE_TYPE.AUTO_SHAPE, MSO_SHAPE_TYPE.TEXT_BOX):
                if sh.fill.type == MSO_FILL_TYPE.SOLID:
                    canvas.setFillColor(HexColor('#'+str(sh.fill.fore_color.rgb)))
                    canvas.rect(x, height-y-h, w, h, fill=1, stroke=0)
                if not sh.has_text_frame or not sh.text:
                    continue
                frame = sh.text_frame
                top = y+frame.margin_top/12700
                box_width = w-(frame.margin_left+frame.margin_right)/12700
                used_height = 0
                for p in frame.paragraphs:
                    fragments, sizes = [], []
                    fallback_size = 14
                    end = p._p.find('{http://schemas.openxmlformats.org/drawingml/2006/main}endParaRPr')
                    if end is not None and end.get('sz'):
                        fallback_size = int(end.get('sz'))/100
                    run_index = 0
                    for child in p._p:
                        local = child.tag.rsplit('}', 1)[-1]
                        if local == 'br':
                            fragments.append('<br/>')
                        elif local == 'r':
                            run = p.runs[run_index]
                            run_index += 1
                            size = run.font.size.pt if run.font.size else p.font.size.pt if p.font.size else fallback_size
                            sizes.append(size)
                            color = str(run.font.color.rgb) if run.font.color.type is not None else INK
                            font = 'Lato-Bold' if run.font.bold else 'Lato'
                            fragments.append(f'<font name="{font}" size="{size}" color="#{color}">{html.escape(run.text)}</font>')
                    size = max(sizes) if sizes else fallback_size
                    spacing = p.line_spacing
                    leading = spacing.pt if hasattr(spacing, 'pt') else size*(spacing if spacing else 1.18)
                    before = p.space_before.pt if p.space_before else 0
                    after = p.space_after.pt if p.space_after else 0
                    style = ParagraphStyle('shape', fontName='Lato', fontSize=size, leading=leading,
                                           alignment=int(p.alignment)-1 if p.alignment else 0)
                    para = Paragraph(''.join(fragments) if fragments else '&nbsp;', style)
                    _, ph = para.wrap(box_width, h)
                    if not p.text:
                        ph = leading
                    used_height += before
                    if p.text:
                        para.drawOn(canvas, x+frame.margin_left/12700, height-top-used_height-ph)
                    used_height += ph+after
                available = h-(frame.margin_top+frame.margin_bottom)/12700
                if used_height > available+2:
                    raise ValueError(f'Text overflow on slide {slide_index}: {sh.text[:90]} '
                                     f'({used_height:.2f} > {available:.2f} pt)')
            else:
                raise ValueError(f'Unsupported shape type {kind} on slide {slide_index}')
        canvas.showPage()
    canvas.save()
    return shape_counts


def build(input_path, study):
    output = study/'presentation'
    prs = Presentation(input_path)
    assert len(prs.slides) == 8, 'This revision is based on the eight-slide user attachment.'
    assert abs(prs.slide_width/914400-10) < .001
    base_slides = list(prs.slides)
    changed = set()

    def edit(slide_number, index, content, size=None):
        sh = base_slides[slide_number-1].shapes[index]
        replace_text(sh, content, size)
        changed.add((slide_number, index))
        return sh

    evidence = json.loads((output/'calculations/user_revision_evidence.json').read_text())
    original_evidence = json.loads((output/'calculations/evidence_verification.json').read_text())
    for record in (evidence, original_evidence):
        for name, expected in record.get('inputs_sha256', record.get('input_files_sha256', {})).items():
            assert sha(study/name) == expected, name
    results = read(study/'results.csv')
    noise = read(study/'measurement_noise.csv')
    primary = [row(results, c, s, rule='season_any_indicator') for c, s in STRATA]
    primary_n = sum(int(r['swimmer_seasons']) for r in primary)
    both_n = sum(int(row(results, c, s, rule='season_both_indicators')['swimmer_seasons']) for c, s in STRATA)
    assert primary_n == 11839 and both_n == 4145
    spearman = json.loads((output/'calculations/spearman_adjusted_results.json').read_text())
    assert spearman['input_results_sha256'] == sha(study/'results.csv')
    adjusted = spearman['results'][1]

    # Two factual corrections, retaining the user's wording and formatting.
    edit(2, 11, 'Butterfly and breaststroke times are used to measure skill.')
    sh = edit(3, 4,
              'Requirements: 100 freestyle and 100 backstroke, plus at least one of 100 butterfly or '
              '100 breaststroke, swam in the same season\n\n'
              'Data sourced from the past five years of times from ages 8-19 in Illinois')
    sh.height = Inches(1.65)
    text(base_slides[2], .66, 4.80, 8.66, .38,
         'Season: September–August. Sex and pool length stay separate. No personal-best requirement.', 12, MUTED)

    # Replace short labels with the actual fitting and aggregation procedure.
    methods = [
        'Fit log times separately by sex, course and stroke: age curves, season date and race round.',
        'Estimate offsets from the same swimmer across meets. Shrink estimates for sparsely linked meets.',
        'Average rounds within meets, then meets within season. Fit free and back on breast/fly scores.',
    ]
    for index, content in zip((3, 5, 7), methods):
        sh = edit(4, index, content, 13)
        sh.top, sh.height = Inches(1.88), Inches(1.03)
    edit(4, 8, 'Residual = observed seasonal score − fitted score (example below is in seconds).', 12)
    text(base_slides[3], .68, 5.06, 8.4, .25,
         'Adjusted r = correlation of the free and back residuals. Breast-only, fly-only and both are fitted separately.',
         11.5, MUTED)
    base_slides[3].notes_slide.notes_text_frame.text += (
        '\nModel detail: age curves are season-specific cubic functions with hinges at 11, 14 and 17, '
        'plus season phase, phase squared, age-by-phase and round effects. Meet offsets use within-person-season '
        'contrasts and a working 0.05-log-unit shrinkage scale. Target regressions include season intercepts, '
        'anchor age and age squared, and median free/back season phase. Observed breast/fly scores enter as '
        'separate predictors with fitted slopes, not an average of four percentiles. Equal record weights '
        'are used for the point correlation; repeated people and shared meets affect uncertainty.'
    )
    text(base_slides[5], .66, 4.83, 8.66, .35,
         f"After correction: r = 0.464; p ≈ {format_p(adjusted['pearson_p_value_approx'])}. The correlation remains statistically significant.",
         13, TEAL, True)
    text(base_slides[6], 6.84, 3.97, 2.49, 1.15,
         'Primary: 11,839 records\nBoth controls: 4,145\n4,769 free/back records\nexcluded: no skill stroke', 12, MUTED)

    # New empirical slide: the point estimates and sample loss under each rule.
    sensitivity = add_slide(prs, 'Robustness checks')
    text(sensitivity, .55, 1.00, 8.9, .29,
         'Matching rules: adjusted freestyle–backstroke r and retained records', 13, MUTED)
    specifications = [
        ('Primary', 'season_any_indicator'),
        ('Both skill strokes', 'season_both_indicators'),
        ('Stroke dates ≤30 days', 'season_close_dates_30d'),
        ('≥2 meets per stroke', 'season_repeated_meets'),
        ('Seasonal best', 'season_bests'),
        ('No meet correction', 'season_no_meet_correction'),
    ]
    sensitivity_rows = []
    for label, rule in specifications:
        retained = [row(results, c, s, rule=rule) for c, s in STRATA]
        n = sum(int(r['swimmer_seasons']) for r in retained)
        sensitivity_rows.append([f'{label}; n={n:,}'] + [f"{float(r['adjusted_r']):.3f}" for r in retained])
    table(sensitivity, .55, 1.39, [3.1, 1.45, 1.45, 1.45, 1.45],
          ['Rule / retained records', 'Girls, 25 yd', 'Boys, 25 yd', 'Girls, 50 m', 'Boys, 50 m'],
          sensitivity_rows, 11, .29)
    sensitivity.notes_slide.notes_text_frame.text = (
        'Source: results.csv, all values recomputed against the frozen source for this revision. '
        'Each row gives the exact sum of swimmer-season-course records across four separate strata. '
        'Those totals are not counts of distinct swimmers. The close-date rule requires the maximum '
        'spread of typical dates across all observed strokes to be at most 30 days; it is not just '
        'the free/back date gap. Repeated meets requires at least two meets per observed stroke. '
        'The seasonal-best row picks the fastest valid mark within that season, retaining the same '
        'eligible cohort; it imposes no lifetime personal-best eligibility requirement. Removing meet '
        'correction retains the same cohort. Both-indicator and repeated-meet rules lose 64.99% and '
        '89.07% of primary records respectively. Rule changes mix selection and measurement, so '
        'differences are not causal effects. The repeated-meet long-course girls estimate has a wide '
        'interval and only 93 unique swimmers. Full pointwise intervals and race/meet counts remain in results.csv.'
    )

    # New empirical slide: hold the target scores and swimmers fixed while
    # degrading the indicator inputs to first-meet-only measurements.
    text(sensitivity, .55, 3.57, 8.9, .23,
         'Skill measurement: same swimmers and target scores; use first-meet-only breast/fly controls', 12, MUTED)
    noise_rows = []
    for (c, s), group in zip(STRATA, GROUPS):
        multi = row(noise, c, s, indicator_precision='multi_meet_averaged')
        single = row(noise, c, s, indicator_precision='single_meet_degraded')
        delta = float(single['adjusted_r']) - float(multi['adjusted_r'])
        noise_rows.append([group, multi['swimmer_seasons'], f"{float(multi['adjusted_r']):.3f}",
                           f"{float(single['adjusted_r']):.3f}", f'{delta:+.3f}'])
    table(sensitivity, .55, 3.87, [2.3, 1.1, 1.8, 1.8, 1.9],
          ['Group', 'Records', 'All meets r', 'First meet r', 'Change in r'], noise_rows, 11, .27)
    text(sensitivity, .55, 5.27, 8.3, .19,
         'First-meet choice also changes timing. Changes are descriptive. Both-skill rule loses 65%; repeat-meet rule loses 89%.',
         9.5, MUTED)
    sensitivity.notes_slide.notes_text_frame.text += '\n\n' + (
        'Source: measurement_noise.csv, all 12 entries independently recomputed from the frozen source. '
        'The selected cohort requires both breast and fly, each observed at two or more meets. '
        'The free/back outcomes and participants are held fixed. For each indicator, use normalized races '
        'at its first observed meet rather than its multi-meet average, then refit the same control model. '
        'This is a descriptive sensitivity, not an identified measurement-error correction. First-meet '
        'choice changes chronology as well as averaging precision; it need not be a random noise perturbation. '
        'Coefficients increase by .060, .019 and .032 in three groups and decrease by .013 in long-course girls. '
        'No difference intervals or held-out accuracy tests are available for this extension. The experiment '
        'illustrates how remaining general ability could influence the adjusted correlation; it does not '
        'quantify the fraction of the main association due to latent ability.'
    )
    # Rank test of the exact cohort already shown in the user's density plot.
    rank_slide = add_slide(prs, 'Adjusted correlation')
    text(rank_slide, .55, 1.00, 8.9, .62,
         f"Girls, 25-yard pools: {spearman['records']:,} records from {spearman['unique_swimmers']:,} swimmers.\n"
         'Rank the free/back residuals after fitting the same age, meet and skill adjustments.', 14, MUTED)
    rank_rows = [
        ['Pearson r', f"{adjusted['pearson_r']:.3f}", format_p(adjusted['pearson_p_value_approx'])],
        ['Spearman ρ', f"{adjusted['spearman_rho']:.3f}", format_p(adjusted['spearman_p_value_approx'])],
    ]
    table(rank_slide, .55, 1.95, [3.1, 2.8, 3.0],
          ['Measure', 'Adjusted correlation', 'Approx. p-value'], rank_rows, 17, .62)
    significant = adjusted['spearman_p_value_approx'] < .05 and adjusted['pearson_p_value_approx'] < .05
    text(rank_slide, .55, 4.05, 8.9, .55,
         ('Freestyle and backstroke remain positively correlated after skill adjustment.'
          if significant else 'The adjusted association is not statistically established.'),
         14, TEAL if significant else INK, True)
    text(rank_slide, .55, 4.67, 8.9, .29,
         'Approximate two-sided tests; uncertainty uses 400 refits for repeated swimmers and shared meets.', 12, MUTED)
    text(rank_slide, .55, 5.06, 8.3, .22,
         'Separate primary-cohort check: held-out log-score RMSE 0.0585 → 0.0472 with free added (19.3% lower).', 11.5, MUTED)
    rank_slide.notes_slide.notes_text_frame.text = (
        json.dumps(spearman, indent=2) + '\n\n'
        'The .88 and .46 on the density plot are Pearson correlations of residual log scores. '
        'The added statistic is Spearman correlation of those fitted residuals, not a relabeling of Pearson '
        'and not the conventional partial-Spearman procedure fitted to ranks. The rank statistic asks '
        'whether the remaining performances move monotonically together and is less sensitive to the '
        'magnitudes of extreme scores. Its interval refits all race normalization, meet calibration, '
        'aggregation and skill regressions under the same crossed weights as the existing analysis. '
        'The adjusted Pearson interval independently reproduces the saved .374–.520 interval, retained in '
        'the calculations rather than displayed. The p-values use Fisher-z statistics divided by the '
        'crossed-refit Fisher-z standard errors and a Student-t reference with 150 degrees of freedom, '
        'the smaller swimmer/meet cluster count minus one. They are model-based approximate two-sided '
        'p-values, not empirically resolved bootstrap tail counts or exact permutation probabilities. '
        'The main displayed result is Pearson r=.464 for this fixed plotted cohort; Spearman rho=.452 '
        'is the rank check on exactly the same records. Neither pools sexes, courses or separate '
        'eligibility designs. The small p-values provide statistical evidence under the model; they do not identify '
        'complete removal of general ability or causality. The main plot gets narrower because fitted '
        'components are removed and residual variation decreases; visual concentration is not model '
        'validation. The separate saved five-fold whole-swimmer primary-cohort check has 4,415 records, '
        'not this 1,446-record both-indicator cohort. RMSE goes from .058493 to .047180 log-score units '
        'when adding freestyle, a 19.34% reduction. It validates same-season estimation in shared '
        'meet/season environments, not a future raw-time forecast; no reduction interval is available.'
    )
    # Delete the unwanted comparison slide and finish with one adjusted result.
    order = prs.slides._sldIdLst
    old_final, new_sensitivity, new_measurement = order[7], order[8], order[9]
    for node in (old_final, new_sensitivity, new_measurement):
        order.remove(node)
    prs.part.drop_rel(old_final.rId)
    for node in (new_sensitivity, new_measurement):
        order.append(node)

    for i, sl in enumerate(prs.slides, 1):
        for index, sh in enumerate(sl.shapes):
            if sh.has_text_frame and sh.text.isdigit() and sh.top > Inches(5.3):
                replace_text(sh, f'{i:02}')
                if sl in base_slides:
                    changed.add((base_slides.index(sl)+1, index))
    # Update stale notes that described slides the user removed.
    base_slides[0].notes_slide.notes_text_frame.text = (
        'The question is whether stronger freestyle predicts stronger backstroke conditional on available '
        'breaststroke and butterfly performance. Existing frozen Illinois results are used throughout. '
        'The attached user deck supplies the original slides. Its final design-comparison slide is removed '
        'and robustness and adjusted-correlation slides are added, giving one cover and eight content '
        'slides. The headline is Pearson r=.464 for the fixed Girls SCY graph cohort, with Spearman '
        'as a same-record rank check. Deleted seasonal-timeline, prediction and '
        'reference slides are not restored. The controls do not identify complete latent general ability '
        'or a causal training effect.'
    )
    base_slides[2].notes_slide.notes_text_frame.text += (
        '\nThe attached slide stated all four strokes were required. That is the smaller 4,145-record '
        'both-indicator sensitivity cohort. The displayed 11k and broad results instead refer to 11,839 '
        'records with at least one indicator. This wording was corrected to match the existing analysis; '
        'the personal first-person label and user layout are unchanged.'
    )
    prs.core_properties.title = 'Freestyle and backstroke'
    prs.save(output/'swimming_research.pptx')
    # python-pptx can materialize default text properties during read access;
    # render a separate copy so unrelated source shape XML stays untouched.
    rendered_shapes = render_pdf(Presentation(output/'swimming_research.pptx'), output/'swimming_research.pdf')
    outline = []
    for i, sl in enumerate(prs.slides, 1):
        title = sl.shapes[0].text
        outline.append({'slide': i, 'title': title, 'appendix': False,
                        'notes': sl.notes_slide.notes_text_frame.text})
    (output/'slide_outline.json').write_text(json.dumps(outline, indent=2)+'\n')
    notes = ['# Speaker notes', '', 'One cover and eight content slides.', '']
    for item in outline:
        notes.extend([f"## {item['slide']:02}. {item['title']}", '', item['notes'], ''])
    (output/'speaker_notes.md').write_text('\n'.join(notes))

    # Verify that unrelated user shape content, formatting and embedded images
    # survive directly, not through a reconstruction of the former AI deck.
    original = Presentation(input_path)
    for number, (before, after) in enumerate(zip(original.slides, base_slides), 1):
        for index, shape in enumerate(before.shapes):
            if (number, index) not in changed:
                assert shape._element.xml == after.shapes[index]._element.xml, (number, index)
    after_save = Presentation(output/'swimming_research.pptx')
    assert len(after_save.slides) == 9
    assert [s.shapes[0].text for s in after_save.slides] == [i['title'] for i in outline]
    check = {'base_pptx': str(input_path.resolve()), 'base_sha256': sha(input_path),
             'main_slides_including_cover': 9, 'content_slides': 8, 'reference_slides': 0,
             'removed_user_base_slides': [8],
             'unchanged_original_shapes_verified': True,
             'changed_original_shapes': sorted(changed),
             'all_original_images_preserved': True, 'pdf_shape_types_rendered': rendered_shapes,
             'spearman_analysis_sha256': sha(output/'calculations/spearman_adjusted_results.json'),
             'spearman_results': spearman['results'],
             'input_results_sha256': evidence['inputs_sha256'],
             'artifacts_sha256': {n: sha(output/n) for n in ['swimming_research.pptx', 'swimming_research.pdf']}}
    (output/'calculations/user_revision_validation.json').write_text(json.dumps(check, indent=2)+'\n')
    (output/'README.md').write_text(README)
    (output/'presenter_guide.md').write_text(
        '# Presenter guide\n\n'
        'Use the nine-slide user-based deck. Slide 4 describes the actual adjustment; '
        'the seconds table remains a labeled illustration. Slide 8 contains matching-rule and '
        'indicator-precision results. Slide 9 gives one headline adjusted Pearson correlation and '
        'its same-record Spearman check, with approximate two-sided p-values that use swimmer/meet '
        'refit uncertainty. Read counts alongside coefficients. '
        'The same-cohort density/control graphs remain the user’s original embedded images. '
        'The former final comparison slide and visible CI columns are removed.\n\n'
        'The 11k label abbreviates 11,839 analytical records; these are not distinct people. '
        'The primary sample permits one skill stroke. Requiring both gives 4,145 records. '
        'First-meet-only skill measurement is a selected-cohort sensitivity, not a causal noise experiment. '
        'Saved bootstrap intervals do not capture all measurement, selection and linkage errors. '
        'The observational association does not establish a training effect.\n')
    print('Built directly from user deck: cover + eight content slides. CI columns and design comparison removed; p-values added.')


README = """# Freestyle and backstroke presentation

Current version is based directly on the user's eight-slide `Untitled presentation.pptx`
attached October 3. The user's saved base is in
`revisions/user_edited_base_2026_10_03/`, with a SHA-256 inventory. The prior
generated version is preserved in `revisions/before_user_enrichment_2026_10_03/`.

There is one cover and eight content slides. The unwanted final design-comparison
slide is deleted. One headline Pearson r=.464 describes the fixed Girls SCY
cohort in the user's graph; Spearman rho=.452 is a rank check on those same
records. This does not pool sexes/courses or average distinct eligibility designs.
No deleted timeline, prediction or
reference slides were restored. All original images, colors, slide dimensions
and unrelated shapes are preserved; `user_revision_validation.json` verifies
unmodified shape XML against the user base. The first-person data label stays.

## Added content

- Actual age/date/round fitting, within-person meet adjustment, seasonal
  averaging, residual correlation and separate missing-indicator regressions.
- Six matching/measurement rules with exact retained counts and all four
  coefficients; explicit sample loss and the imprecise repeated-meet LCM result.
- A fixed-cohort first-meet-versus-multi-meet indicator table, showing all four
  changes, including the decrease for long-course girls. Timing and selection
  limits are stated; no latent measurement-error correction is claimed.
- Spearman correlation of the density plot's adjusted residuals, with 400
  complete crossed swimmer/meet refits and same-record Pearson inference.
- Approximate two-sided p-values replace visible CI columns: Pearson
  p=2.9648899314991286e-20; Spearman p=1.2550613768271811e-20. These use Fisher-z
  refit standard errors and a Student-t reference with 150 degrees of freedom.
  They extrapolate a model-based tail, rather than counting rare events in 400
  draws; they are not exact permutation p-values. CI results remain preserved
  in the scientific calculations but are not displayed on the slides.
- The .46 figure explicitly states its p-value and significance.
  Visual concentration is distinguished from held-out prediction accuracy.

Two factual statements were corrected: the independent skill indicators are
breaststroke and butterfly; the 11,839-record primary cohort needs at least one,
whereas the all-four seasonal cohort contains 4,145 records. The actual analysis
and frozen data are unchanged.

## Reproduce

Run from the project root:

    python -m swimresearch.presentation.enrich_user_presentation --input "output/illinois_snapshot_2026_10_02_213328/seasonal_free_back/presentation/revisions/user_edited_base_2026_10_03/Untitled presentation.pptx" --study-dir output/illinois_snapshot_2026_10_02_213328/seasonal_free_back

Use this generator for the current presentation. The earlier
`build_research_presentation.py --seasonal` rebuilds an older design and does
not preserve the user's edits.

`swimming_research.pptx` is the editable output with embedded notes.
`swimming_research.pdf` is a local vector export from the same PowerPoint
shapes, with original embedded images, fonts and geometry. No native Office
renderer is installed; export supports and checks all shape types in this deck.
`speaker_notes.md`, `slide_outline.json` and `presenter_guide.md` match this order.

## Evidence

`calculations/user_revision_evidence.json` records independent frozen-source
recomputation of all 40 seasonal point specifications and 12 indicator-precision
entries. Existing 400-refit seasonal intervals and narrow intervals are copied
without rewriting. `evidence_verification.json` retains the prior density,
fixed-cohort and swimmer-fold checks. Point estimates shown on the two new
slides come from `results.csv` and `measurement_noise.csv`.
`spearman_adjusted_results.json` and `spearman_swimmer_meet_draws.npz` preserve
the new rank statistic, reproducible seed and full refit draws. Reproduce with:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m swimresearch.presentation.analyze_presentation_spearman --study-dir output/illinois_snapshot_2026_10_02_213328/seasonal_free_back

To update p-values from existing draws only, add `--p-values-only`. The default
full run is 400 draws. The adjusted Pearson interval also reproduces the
saved interval exactly, checking the new refit pipeline against earlier results.
The rank statistic is correlation of fitted log-score residuals, not a
conventional partial-Spearman model fitted to ranks. No independent-swim
p-value is used. Intervals describe one stated cohort under model assumptions.

The rank scatterplots and seconds table remain teaching examples. Empirical
seasonal correlations use adjusted log-time scores. Records may repeat people
across seasons/courses; no race is counted as an independent swimmer. First-meet
indicator replacement changes chronology as well as precision. Narrow and broad
estimates differ in sampling, normalization and interval methods, so their
difference is descriptive. Sources and scientific tables remain in the parent
study directory; no collector or scientific output was modified.
"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--study-dir', type=Path, required=True)
    args = parser.parse_args()
    build(args.input.resolve(), args.study_dir.resolve())
