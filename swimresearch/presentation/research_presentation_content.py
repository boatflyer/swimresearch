"""Research talk: free/back agreement beyond persistent and measured skill."""
import csv
import json

NAVY='#122C42'
TEAL='#007F86'
MUTED='#586A78'


def build_slides(d, figs, rows, collection, output):
    parent=output.parent/'stroke_extensions'
    within=list(csv.DictReader((parent/'within_swimmer.csv').open()))
    skill_dir=output.parent/'free_back_skill'
    expanded_dir=output.parent/'stroke_skill'
    expanded=(expanded_dir/'summary.json').exists()
    result_dir=expanded_dir if expanded else skill_dir
    summary=json.loads((result_dir/'summary.json').read_text())
    total_tests=summary['total_unique_tests'] if expanded else summary['total_tests']
    current=list(csv.DictReader((result_dir/'results.csv').open()))
    free_joint=[r for r in current if (r['stroke_a'],r['stroke_b'],r['metric'])==('free','back','rank')
                and r['model'] in ('joint','breast_fly')]
    free_joint_sig=sum(float(r['holm_p_all_tests'])<.05 for r in free_joint)
    family_description=('40 original tests, 24 within-swimmer tests and 120 other-stroke-adjusted specifications. '
                        'The latter include all six pairs and sensitivities. Twelve prior freestyle-controlled '
                        'tests are reproduced and counted only once.' if expanded else
                        '76 historical tests and 20 direct free/back tests and sensitivities.')
    w=next(r for r in within if (r['course'],r['sex'],r['stroke_a'],r['stroke_b'])==('Y','F','free','back'))
    def slide(title,notes,minutes=1.0,kicker='Stroke performance'):
        d.new(title,kicker,notes,minutes,False)
    def text(body,y=6.15,size=24,color=TEAL,bold=True):
        d.text(.85,y,11.6,.8,body,size=size,color=color,bold=bold)
    def eq(name,expression,x,y,w,h,color=TEAL):
        d.equation(name,expression,x,y,w,h,color)

    slide('Freestyle and Backstroke',
          'The question is whether better freestyle is associated with better backstroke beyond general swimming performance. Raw correlations mix general ability and stroke-specific association. Two complementary tests address that concern: remove persistent person-specific ranks across meets, and directly correlate free/back residuals after adjusting for observed breaststroke and butterfly performance. These other strokes exclude both targets from the skill proxy. Neither test identifies all latent skill or a causal training effect.',.7,'Illinois swimming research')
    d.text(.85,2.0,11.6,1.55,'Better freestyle accompanies\nbetter backstroke',size=39,bold=True)
    d.text(.85,4.12,11.6,1.1,'The association remains after adjusting\nfor performance in the other strokes.',size=29,color=TEAL)
    d.text(.85,6.13,11.6,.55,'500K+ screened race results · Paired 100s · Illinois swimming',size=22,color=MUTED)

    slide('Top-quarter freestyle usually comes with top-quarter backstroke',
          'Condition on the fastest-quarter freestyle performances. Of those, about 68–71 percent also fall in the fastest backstroke quarter. This is not the chance of any two swims occupying the same arbitrary quarter, nor the unconditional chance of being in the top quarter of both. Independent pairing within the same peer groups gives around 26 percent, rather than exactly 25 percent because discrete ranks and ties make quarter sizes approximate. The plotted baseline uses the actual marginal group frequencies. These are descriptive proportions among swimmers who raced both strokes, not future prediction accuracy. SCY means short-course yards; LCM means long-course meters.',1.15,'Observed result · free/back')
    d.text(.85,1.72,11.6,.75,'Among the fastest quarter in freestyle, how many are also in backstroke’s fastest quarter?',size=22)
    d.image(figs['top_quarter_overlap'],.65,2.55,12.05,3.55)
    text('About 70% observed; about 26% under independent pairing.',6.35,size=24)

    slide('Every stroke pair shows strong agreement—but why?',
          'The twenty-four original comparisons all show strong positive association. Each cell uses swimmers who raced that pair; cells need not use identical samples. The diagonal is self-correlation. These results describe agreement after matching age, sex, meet and course. They still combine stable differences between swimmers with variation in their performances across meets. A generally strong swimmer can rank well in every stroke without any stroke-specific training transfer. We cannot infer a uniquely strongest pair from separate coefficients without a direct contrast.',1.1,'Starting result · overall performance')
    d.image(figs['stroke_heatmap'],.65,1.83,12.05,3.85)
    d.text(.85,5.96,11.6,1.0,'A swimmer who is consistently fast in every stroke\nwill contribute to these correlations.',size=26,color=TEAL,bold=True)

    slide('Each observation pairs two 100s at the same meet',
          'The frozen input contains over half a million screened rows; the original selector retains around 170 thousand individual 100 records across identity qualities. Primary paired tests use linked identities, ages 8–19, valid times and SCY or LCM. Select the fastest valid round per swimmer, meet and stroke. Require both strokes and matching exact age. Rank among eligible peers who contested the same pair at the same meet, exact age, sex and course, with at least eight eligible swimmers. This eligibility threshold is a within-meet ranking rule, not the study sample size. Individual comparisons contain hundreds to thousands of pairs; a swimmer can contribute at multiple meets. No split data are needed.',.9,'Data used')
    d.text(.85,1.95,11.6,.75,'500K+ results screened → 170K+ selected individual 100s',size=29,color=TEAL,bold=True)
    d.text(.85,3.03,11.6,1.12,'Pair the fastest valid race in each stroke\nfor the same swimmer at the same meet.',size=28)
    d.text(.85,4.58,11.6,1.05,'Compare peers of the same exact age and sex.\nKeep yards and meters separate.',size=27)
    text('Female SCY free/back: 4K+ paired performances.',6.22,size=25)

    slide('Method: Pearson correlation of within-peer percentile ranks',
          'This is a stratified Spearman-type construction: average-tie ranks within each peer group, centered and divided by group size, then a pooled Pearson correlation. R is the time rank, with fastest equal to one; n is the eligible group size. i indexes a swimmer-meet pair, g the meet/exact-age/sex/course group. x and y are the centered ranks for the two strokes of that paired observation. Negative values mean faster than the group middle. Pooling the sums weights observations, rather than giving each group an equal vote. Ranking within matched peers does not remove a swimmer\'s persistent advantage over those peers.',1.45,'How the original correlations were calculated')
    eq('defined_centered_rank',r'q_{ig}=\frac{R_{ig}-(n_g+1)/2}{n_g}',.85,1.94,5.2,1.04)
    eq('rank_key',r'\begin{aligned}i&:\ \text{swimmer--meet observation}\\g&:\ \text{matched peer group}\\R_{ig}&:\ \text{time rank; 1 is fastest}\\n_g&:\ \text{number of swimmers in group }g\end{aligned}',6.65,1.84,5.65,1.7,color=NAVY)
    eq('defined_pooled_rank',r'r=\frac{\sum_g\sum_{i\in g}x_{ig}y_{ig}}{\sqrt{\left(\sum_g\sum_{i\in g}x_{ig}^{2}\right)\left(\sum_g\sum_{i\in g}y_{ig}^{2}\right)}}',.85,3.91,6.9,1.15)
    eq('pooled_key',r'\begin{aligned}x_{ig},y_{ig}&:\ \text{centered ranks}\\&\quad\text{in the two strokes}\\r&:\ \text{pooled rank correlation}\end{aligned}',8.05,4.02,4.25,1.0,color=NAVY)
    text('Negative centered rank means faster than the group middle.',6.13,size=25)

    slide('Age matching does not remove differences in individual skill',
          'The observed female SCY free/back ranks correlate around 0.77. The plot mixes swimmers who consistently rank fast with meet-to-meet changes in the same person. Conditioning on age and sex does not distinguish those contributions. Nor does clustering the standard errors: clustering adjusts uncertainty for dependent observations, not the coefficient for skill. The next analysis changes the comparison by subtracting each swimmer\'s usual performance rank. The rectangular density uses actual paired ranks with logarithmic counts. The regular rank grid was already diagnosed; this is not a new synthetic dataset.',1.0,'Why another analysis is needed')
    d.image(figs['stroke_coordinates'],.65,1.81,12.05,3.86)
    eq('original_r_only',r'r_{\mathrm{free,back}}\simeq0.77',.85,5.92,4.0,.58)
    d.text(5.22,5.94,7.15,.89,'This still includes swimmers who are\nconsistently better in both strokes.',size=24,color=TEAL,bold=True)

    slide('Compare each swimmer with their own usual rank',
          'This is a swimmer fixed-effects analysis of the existing peer-ranked performances. Retain swimmers who have eligible pairs at two or more meets. Keep the original peer ranks, so the reference groups do not change simply because we select repeat participants. For each stroke separately subtract that swimmer\'s mean across eligible meets. Correlate the resulting departures across all observations. A constant swimmer-specific advantage disappears exactly; each stroke has its own person mean, so this also removes persistent stroke-specific strengths. This controls additive persistent differences in rank, not every manifestation of innate skill. i here denotes a swimmer and t an observed meet, explicitly different from the earlier paired-observation index.',1.6,'Skill adjustment · swimmer fixed effects')
    d.text(.85,1.85,11.6,.94,'Use swimmers observed at multiple meets.\nSubtract each swimmer’s average rank, separately for each stroke.',size=26)
    eq('within_definition',r'\widetilde{x}_{it}=x_{it}-\overline{x}_i,\qquad\widetilde{y}_{it}=y_{it}-\overline{y}_i',.85,3.03,11.5,.8)
    eq('within_variables',r'\begin{aligned}i&:\ \text{swimmer},\quad t:\ \text{meet},\quad x,y:\ \text{peer-centered ranks in the two strokes}\\\overline{x}_i,\overline{y}_i&:\ \text{that swimmer\textquotesingle s average rank across eligible meets}\end{aligned}',.85,4.05,11.5,.87,color=NAVY)
    d.text(.85,5.55,11.6,1.08,'When a swimmer ranks better than their own usual level in freestyle,\ndo they also rank better than usual in backstroke?',size=26,color=TEAL,bold=True)

    slide('Free/back agreement remains within the same swimmers',
          f'Both points in each row use exactly the same repeated-swimmer sample. In female SCY, {w["observations"]} paired meet performances from {w["distinct_identities"]} swimmers give an ordinary correlation of {float(w["repeated_sample_r"]):.3f} and a within-swimmer correlation of {float(w["within_r"]):.3f}. Its approximate clustered interval is {float(w["ci_low"]):.3f} to {float(w["ci_high"]):.3f}. Each of the four free/back comparisons contains more than one thousand paired observations. The change from the original 0.77 to the repeated-sample 0.74 reflects sample selection; only the 0.74 to 0.69 comparison isolates demeaning on the same data. All four adjusted associations survive the current combined Holm correction. No direct test of the difference between the before and after coefficients was performed.',1.45,'Complementary result · repeated swimmers')
    d.image(figs['within_free_back'],.65,1.88,12.05,4.21)
    d.text(.85,6.20,11.6,.78,'Female SCY: 3K+ paired performances · 1K+ swimmers\nBoth estimates use exactly the same observations.',size=22,color=MUTED)

    slide('Persistent swimmer differences do not explain all the agreement',
          'Demeaning removes the observed stroke-specific person averages. For female SCY free/back, around sixty percent of rank variance is between person averages, yet the remaining variation is strongly correlated. A correlation is standardized by the remaining variance, so the small change in r is not the percentage of performance explained by ability. The remaining association is in relative rank deviations, not chronological time improvements. Common training state or fatigue can affect both events. Competitor composition can also move both ranks without any improvement in the swimmer\'s times. Thus this analysis rules out the explanation consisting solely of constant person offsets, but it does not isolate transfer between strokes or fully control changing skill.',1.4,'What the swimmer adjustment establishes')
    d.text(.85,1.97,11.6,1.05,'The same swimmers’ departures from their usual rank\nstill line up across freestyle and backstroke.',size=29,color=TEAL,bold=True)
    d.text(.85,3.61,11.6,.95,'Each swimmer’s persistent rank advantage has been subtracted.',size=27)
    d.text(.85,4.78,11.6,1.35,'Shared fitness or fatigue can still move both performances.\nA stronger field of opponents can also lower both ranks.\nNeither effect demonstrates training transfer.',size=25)

    slide('Measure general performance using the other strokes',
          'Test free/back directly using breaststroke and butterfly as performance proxies. Neither target stroke enters its own control. Require the model events at the same meet, recorded age, sex and course. The joint model includes separate breast and fly ranks. These proxies reflect skill, form and race noise; they are not an identified latent ability measure.',1.2,'Direct free/back test · skill proxies')
    d.text(.85,1.96,11.6,1.06,'Use breaststroke and butterfly performance\nto predict expected freestyle and backstroke ranks.',size=29,color=TEAL,bold=True)
    d.text(.85,3.6,11.6,1.02,'The ability reference excludes both strokes\nwhose relationship we are testing.',size=28)
    d.text(.85,5.17,11.6,1.12,'Are swimmers better than predicted in freestyle\nalso better than predicted in backstroke?',size=27)

    slide('Correlate free/back performance beyond the skill proxies',
          'X is free rank, Y is back rank and Z contains breast and fly ranks. Fit each target on both controls and correlate the residuals. Exact-age/meet intercepts are absorbed by peer centering. Negative residuals mean faster than predicted. Each before/after comparison uses identical observations. Single-control models use larger, different samples, so they are sensitivities rather than pure comparisons of adding a covariate.',1.5,'How the direct adjustment works')
    d.text(.85,1.82,11.6,.72,'Predict each target from breaststroke and butterfly; keep the residuals.',size=24)
    eq('free_back_controls',r'X=\text{free rank},\quad Y=\text{back rank},\quad Z=(\text{breast rank},\text{fly rank})',.85,2.66,11.5,.58,color=NAVY)
    eq('free_back_residuals',r'e_X=X-\widehat X(Z),\qquad e_Y=Y-\widehat Y(Z)',.85,3.74,11.5,.75)
    eq('free_back_partial_r',r'r_{\mathrm{free,back}\mid\mathrm{breast,fly}}=\operatorname{corr}(e_X,e_Y)',.85,4.98,11.5,.71)
    text('Negative residual: faster than the other strokes predict.',6.23,size=25)

    slide('Free/back association remains after other-stroke adjustment',
          f'Joint adjusted rank correlations are about 0.46–0.49, versus 0.83–0.85 on the same observations before adjustment. {free_joint_sig} of four joint rank tests pass the approximate {total_tests}-test Holm correction. The coefficients are unchanged when the correction family expands. The joint samples have only 5–7 meets. Gray is before adjustment, teal is adjusted r with pointwise approximate intervals. Single-control panels use larger three-event samples. Changes in coefficients do not measure a causal fraction explained by ability.',1.6,'Result · same sample before and after within each panel')
    d.image(skill_dir/'free_back_skill.png',.65,1.88,12.05,4.21)
    text('Joint adjustment: r ≈ 0.46–0.49 across both sexes and courses.',6.28,size=25)

    if expanded:
        from itertools import combinations
        STROKES=('free','back','breast','fly')
        PAIRS=tuple(combinations(STROKES,2))
        STRATA=(('Y','F'),('Y','M'),('L','F'),('L','M'))
        primary=[r for r in current if r['model']=='joint' and r['metric']=='rank']
        lookup={(r['stroke_a'],r['stroke_b'],r['course'],r['sex']):r for r in primary}
        slide('The same adjustment applied to all six stroke pairs',
              f'Each pair is controlled for the remaining two strokes, excluding both targets from the skill proxy. '
              f'All six primary models use identical four-event observations and ranking groups within each '
              f'sex/course stratum. All {summary["primary_tests"]} point estimates are positive; '
              f'{summary["primary_significant_holm"]} pass Holm across {total_tests} unique accumulated tests. '
              'Stars indicate Holm p below 0.05, not pointwise intervals excluding zero. Free/back has '
              'the largest point estimate in each group, but no formal between-pair difference test was run. '
              'Joint samples have 84–297 paired performances and only 5–7 meets.',1.6,'Extension · matched four-event samples')
        d.text(.85,1.88,11.6,.75,'Test each pair using the two remaining strokes as skill proxies.',size=27,color=TEAL,bold=True)
        table=[]
        for pair in PAIRS:
            values=[]
            for course,sex in STRATA:
                r=lookup[*pair,course,sex]
                values.append(f'{float(r["adjusted_r"]):.2f}'+('*' if float(r['holm_p_all_tests'])<.05 else ''))
            table.append([f'{pair[0].title()} / {pair[1].title()}',
                          ' + '.join(s.title() for s in STROKES if s not in pair), *values])
        d.table(.85,2.85,[2.2,2.7,1.65,1.65,1.65,1.65],
                ['Pair','Controls','Girls SCY','Boys SCY','Girls LCM','Boys LCM'],table,row_h=.47,size=14)
        d.text(.85,6.32,11.6,.65,f'* Holm p < .05 across {total_tests} tests. All six pairs use the same sample within each group.',size=21,color=MUTED)

    slide('Skill adjustment is informative, but the proxy is imperfect',
          'All twenty free/back estimates are positive, including separate breast and fly adjustment, the mean proxy, and peer-centered log times. Free/back single-control models have 466–904 observations and 12–28 meets. Joint models have 84–297 observations and 5–7 meets. Complete-case selection favors multi-event swimmers; measurement error can leave general ability in both residuals. Other strokes also contain specialization, fitness and fatigue. Point estimates do not establish that free/back is uniquely more related than other pairs.',1.15,'Interpretation and data limits')
    d.text(.85,1.95,11.6,1.05,'Positive association survives several performance proxies\nand a check using times rather than ranks.',size=29,color=TEAL,bold=True)
    d.text(.85,3.62,11.6,1.05,'Joint control: 84–297 performances; only 5–7 meets.\nSingle control: 466–904 performances; 12–28 meets.',size=26)
    d.text(.85,5.35,11.6,1.0,'Other strokes measure some shared ability.\nThey cannot account for every aspect of swimming skill.',size=26,color=MUTED)

    slide('Skill adjustment and multiple testing do different jobs',
          f'Residualization changes the correlation. Holm changes p-values only. The current family contains '
          f'{family_description} This gives {total_tests} unique accumulated tests. '
          'Sort p-values, multiply by the remaining number of tests, enforce monotonicity and cap at one. '
          'Inference is approximate two-way swimmer/meet clustered regression conditional on observed ranks, '
          'with few clusters for the joint models. Multiplicity correction does not fix unmeasured skill, '
          'selection or weak cluster inference.',1.2,'How the evidence is assessed')
    d.text(.85,1.88,11.6,.86,f'{total_tests} accumulated tests, including every new sensitivity analysis.',size=27)
    d.text(.85,2.9,11.6,1.0,'Skill proxies change the performance comparison.\nHolm changes the threshold for statistical evidence.',size=28)
    eq('holm_current_family',rf'p^{{\mathrm{{Holm}}}}_{{(k)}}=\min\!\left\{{1,\max_{{j\leq k}}\big[({total_tests}-j+1)p_{{(j)}}\big]\right\}}',.85,4.43,11.5,.86)
    text('Significance cannot establish that every aspect of skill was removed.',6.34,size=24)

    slide('What we can conclude about freestyle and backstroke',
          'Better freestyle is associated with better backstroke after accounting for observed breaststroke and butterfly performance in the selected cohort. The within-swimmer analysis also finds positive association in deviations from usual ranks. These are separate models, not a single adjustment removing all skill. Residual shared ability, fitness, fatigue and selection remain possible explanations. A causal training-transfer claim needs training data and subsequent change with an appropriate comparison.',1.15,'Conclusion supported by the data')
    d.text(.85,1.94,11.6,1.65,'Better freestyle is associated with better backstroke\neven after accounting for performance\nin breaststroke and butterfly.',size=30,color=TEAL,bold=True)
    d.text(.85,4.13,11.6,1.08,'The same swimmers’ departures from their usual ranks\nalso tend to move together across free and back.',size=27)
    d.text(.85,5.78,11.6,.99,'This does not establish that freestyle training\ncauses backstroke improvement.',size=25,color=MUTED)

    minutes=d.finish(); count=len(d.notes)
    (output/'README.md').write_text(
        '# Freestyle and Backstroke\n\n'
        f'{count} main slides; about {minutes:.1f} minutes. No appendix.\n\n'
        'The direct question is whether free/back association persists after accounting for other-stroke performance. '
        'Breaststroke and butterfly serve as skill proxies, excluding both target strokes. '
        'Joint adjusted rank correlations are about 0.46–0.49 across sex/course groups, '
        'versus 0.83–0.85 before adjustment on identical samples. '
        'Joint samples contain only 5–7 meets; inference is approximate. '
        'The proxies cannot remove every aspect of latent skill.\n\n'
        'The complementary within-swimmer analysis removes stable additive rank advantages. '
        'These analyses use different samples and answer different questions. '
        'Neither estimates a causal training effect.\n\n'
        f'Current correction: {total_tests} unique tests. {family_description} '
        f'Full methods and results: ../{result_dir.name}/.\n\n'
        'Artifacts: swimming_research.pdf, swimming_research.pptx, speaker_notes.md.\n\n'
        'Build: `python -m swimresearch.presentation.build_research_presentation --analysis-dir output/illinois_snapshot_2026_10_02_213328`.\n'
        'Analysis: `python -m swimresearch.analysis.analyze_stroke_skill --analysis-dir output/illinois_snapshot_2026_10_02_213328`.\n')
    print(f'Built {count} main slides, {minutes:.2f} minutes, in {output}')
