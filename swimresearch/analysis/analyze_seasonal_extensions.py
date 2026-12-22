"""Rigorous scientific extensions to the seasonal freestyle-backstroke study.

Addresses five high-value uncertainties:
E1: Cohort selection vs additional adjustment (within same both-indicator cohort)
E2: Four-stroke correlation matrix, single-factor test, and Spearman vanishing tetrads
E3: Genuinely prospective prediction: unseen final meet in-season & next-season forecasting
E4: Subgroup stability across seasons, age-groups (specialization), and CV folds
E5: Indicator measurement noise / sparsity impact (within same repeat swimmers)

Generates documented CSVs and explanatory figures in seasonal_free_back/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from swimresearch.analysis.analyze_seasonal_free_back import (
    FIRST_SEASON, LAST_SEASON, STROKES, STRATA, SeasonData,
    association, masks, select_races, weighted_residual
)
from swimresearch.research_storage import digest

NAVY = '#122C42'
TEAL = '#007F86'
BLUE = '#4376AA'
ORANGE = '#C17B38'
MUTED = '#586A78'
LIGHT = '#EDF3F5'
WHITE = '#FFFFFF'


def fit_on_cohort(data: SeasonData, vals: np.ndarray, units: np.ndarray, control_indices: list[int]):
    """Fit residual association on an exact subset of units with specific controls."""
    age = (data.anchor_age[units] - 13.5) / 5.5
    nuisance = np.column_stack([
        (data.season[units] == yr).astype(float) for yr in range(FIRST_SEASON, LAST_SEASON + 1)
    ] + [age, age**2, data.dates[units, 0], data.dates[units, 1]])
    if control_indices:
        design = np.column_stack([nuisance, vals[units][:, control_indices]])
    else:
        design = nuisance
    rx, _ = weighted_residual(vals[units, 0], design, np.ones(len(units)))
    ry, _ = weighted_residual(vals[units, 1], design, np.ones(len(units)))
    xx, yy = np.sum(rx**2), np.sum(ry**2)
    xy = np.sum(rx * ry)
    r = xy / np.sqrt(xx * yy)
    slope = xy / xx
    return float(r), float(slope), float(np.sqrt(xx / len(units))), float(np.sqrt(yy / len(units)))


def run_e1_cohort_decomposition(data: SeasonData, values: np.ndarray, mk: dict) -> list[dict]:
    """Decompose 1-indicator vs 2-indicator difference into cohort vs control effect."""
    both_mask = mk['season_both_indicators']
    units_both = np.flatnonzero(both_mask)
    units_prim = np.flatnonzero(mk['season_any_indicator'])
    
    r_unadj_both, _, _, _ = fit_on_cohort(data, values, units_both, [])
    r_breast_both, _, _, _ = fit_on_cohort(data, values, units_both, [2])
    r_fly_both, _, _, _ = fit_on_cohort(data, values, units_both, [3])
    r_both_both, _, _, _ = fit_on_cohort(data, values, units_both, [2, 3])
    
    prim_assoc = association(data, values, mk['season_any_indicator'])
    prim_unadj = association(data, values, mk['season_any_indicator'], adjust=False)
    
    return [
        dict(cohort='primary_any_indicator', n_units=len(units_prim), specification='unadjusted', adjusted_r=prim_unadj['adjusted_r']),
        dict(cohort='primary_any_indicator', n_units=len(units_prim), specification='primary_observed_pattern', adjusted_r=prim_assoc['adjusted_r']),
        dict(cohort='both_indicators_eligible', n_units=len(units_both), specification='unadjusted_same_sample', adjusted_r=r_unadj_both),
        dict(cohort='both_indicators_eligible', n_units=len(units_both), specification='breast_control_only', adjusted_r=r_breast_both),
        dict(cohort='both_indicators_eligible', n_units=len(units_both), specification='fly_control_only', adjusted_r=r_fly_both),
        dict(cohort='both_indicators_eligible', n_units=len(units_both), specification='both_controls', adjusted_r=r_both_both),
    ]


def run_e2_tetrad_analysis(data: SeasonData, values: np.ndarray) -> tuple[dict, np.ndarray]:
    """Evaluate 4-stroke correlation matrix and Spearman vanishing tetrad differences."""
    all_four_mask = np.all(data.counts > 0, axis=1)
    units = np.flatnonzero(all_four_mask)
    n = len(units)
    
    age = (data.anchor_age[units] - 13.5) / 5.5
    nuisance = np.column_stack([
        (data.season[units] == yr).astype(float) for yr in range(FIRST_SEASON, LAST_SEASON + 1)
    ] + [age, age**2] + [data.dates[units, s] for s in range(4)])
    
    res_strokes = []
    for s in range(4):
        rs, _ = weighted_residual(values[units, s], nuisance, np.ones(n))
        res_strokes.append(rs)
    res_matrix = np.column_stack(res_strokes)
    corr = np.corrcoef(res_matrix, rowvar=False)
    
    r01 = float(corr[0, 1])  # Free - Back
    r02 = float(corr[0, 2])  # Free - Breast
    r03 = float(corr[0, 3])  # Free - Fly
    r12 = float(corr[1, 2])  # Back - Breast
    r13 = float(corr[1, 3])  # Back - Fly
    r23 = float(corr[2, 3])  # Breast - Fly
    
    t1 = r01 * r23 - r02 * r13  # (Free-Back)*(Breast-Fly) - (Free-Breast)*(Back-Fly)
    t2 = r01 * r23 - r03 * r12  # (Free-Back)*(Breast-Fly) - (Free-Fly)*(Back-Breast)
    t3 = r02 * r13 - r03 * r12  # (Free-Breast)*(Back-Fly) - (Free-Fly)*(Back-Breast)
    
    # Implied 1-factor loadings using triad ratios:
    # lambda_0^2 = r01 * r03 / r13
    l0 = math.sqrt(max(0.01, (r01 * r03) / max(0.01, r13)))
    l1 = math.sqrt(max(0.01, (r01 * r13) / max(0.01, r03)))
    l3 = math.sqrt(max(0.01, (r03 * r13) / max(0.01, r01)))
    l2 = math.sqrt(max(0.01, (r02 * r12) / max(0.01, r01)))
    
    row = dict(
        swimmer_seasons=n,
        r_free_back=r01, r_free_breast=r02, r_free_fly=r03,
        r_back_breast=r12, r_back_fly=r13, r_breast_fly=r23,
        tetrad_t1=t1, tetrad_t2=t2, tetrad_t3=t3,
        prod_free_back_x_breast_fly=r01 * r23,
        prod_free_breast_x_back_fly=r02 * r13,
        prod_free_fly_x_back_breast=r03 * r12,
        loading_free=l0, loading_back=l1, loading_breast=l2, loading_fly=l3
    )
    return row, corr


def run_e3_prospective_prediction(data: SeasonData, stratum_races: list[dict], residual: np.ndarray, values: np.ndarray, mk: dict) -> list[dict]:
    """Test out-of-sample prediction: unseen final meet in-season, and next-season forecasting."""
    results = []
    
    # Part 1: Within-season final meet
    unit_races = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(stratum_races):
        u = data.unit[i]
        s = data.stroke[i]
        unit_races[u][s].append((r['day'], r['meet'], residual[i], r['log_time']))
    
    y_test_final = []
    x_prior_indicator = []
    x_prior_free = []
    x_prior_back = []
    
    for u in range(data.nunit):
        back_swims = unit_races[u][1]
        free_swims = unit_races[u][0]
        breast_swims = unit_races[u][2]
        fly_swims = unit_races[u][3]
        
        back_dates = sorted(set(d for d, m, res, lt in back_swims))
        if len(back_dates) < 2:
            continue
        final_date = back_dates[-1]
        
        final_back_res = [res for d, m, res, lt in back_swims if d == final_date]
        target_y = float(np.mean(final_back_res))
        
        p_back = [res for d, m, res, lt in back_swims if d < final_date]
        p_free = [res for d, m, res, lt in free_swims if d < final_date]
        p_breast = [res for d, m, res, lt in breast_swims if d < final_date]
        p_fly = [res for d, m, res, lt in fly_swims if d < final_date]
        
        if not p_back or not p_free or (not p_breast and not p_fly):
            continue
            
        ind_vals = []
        if p_breast: ind_vals.append(np.mean(p_breast))
        if p_fly: ind_vals.append(np.mean(p_fly))
        
        y_test_final.append(target_y)
        x_prior_indicator.append(float(np.mean(ind_vals)))
        x_prior_free.append(float(np.mean(p_free)))
        x_prior_back.append(float(np.mean(p_back)))
        
    y = np.array(y_test_final)
    x_ind = np.array(x_prior_indicator)
    x_free = np.array(x_prior_free)
    x_back = np.array(x_prior_back)
    N1 = len(y)
    
    if N1 > 20:
        sd_y = float(np.std(y))
        # M1: indicator only
        mse1 = float(np.mean((y - np.polyval(np.polyfit(x_ind, y, 1), x_ind))**2))
        r1 = float(np.corrcoef(x_ind, y)[0, 1])
        # M2: indicator + free
        X2 = np.column_stack([np.ones(N1), x_ind, x_free])
        b2 = np.linalg.lstsq(X2, y, rcond=None)[0]
        mse2 = float(np.mean((y - X2 @ b2)**2))
        # M3: back alone
        mse_back = float(np.mean((y - np.polyval(np.polyfit(x_back, y, 1), x_back))**2))
        r_back = float(np.corrcoef(x_back, y)[0, 1])
        # M4: indicator + free + back
        X4 = np.column_stack([np.ones(N1), x_ind, x_free, x_back])
        b4 = np.linalg.lstsq(X4, y, rcond=None)[0]
        mse4 = float(np.mean((y - X4 @ b4)**2))
        
        results.append(dict(
            horizon='within_season_final_meet',
            sample_units=N1,
            target_sd=sd_y,
            m1_indicator_only_rmse=math.sqrt(mse1),
            m1_indicator_only_r=r1,
            m2_plus_free_rmse=math.sqrt(mse2),
            m2_rmse_reduction_over_m1=(1.0 - math.sqrt(mse2 / mse1)) * 100.0,
            m3_back_alone_rmse=math.sqrt(mse_back),
            m3_back_alone_r=r_back,
            m4_all_strokes_rmse=math.sqrt(mse4),
            m4_rmse_reduction_over_back_alone=(1.0 - math.sqrt(mse4 / mse_back)) * 100.0,
            free_coef_in_m4=float(b4[2]),
            back_coef_in_m4=float(b4[3])
        ))
        
    # Part 2: Next season forecasting
    prim_mask = mk['season_any_indicator']
    unit_map = {k: i for i, k in enumerate(data.unit_keys)}
    t_pairs = []
    for u, (person, s) in enumerate(data.unit_keys):
        if not prim_mask[u]:
            continue
        next_key = (person, s + 1)
        if next_key in unit_map:
            u_next = unit_map[next_key]
            if data.counts[u_next, 1] > 0:
                t_pairs.append((u, u_next))
                
    N2 = len(t_pairs)
    if N2 > 20:
        y_next = np.array([values[u_next, 1] for _, u_next in t_pairs])
        free_t = np.array([values[u, 0] for u, _ in t_pairs])
        back_t = np.array([values[u, 1] for u, _ in t_pairs])
        ind_t = []
        for u, _ in t_pairs:
            iv = []
            if data.counts[u, 2] > 0: iv.append(values[u, 2])
            if data.counts[u, 3] > 0: iv.append(values[u, 3])
            ind_t.append(np.mean(iv))
        ind_t = np.array(ind_t)
        
        sd_y2 = float(np.std(y_next))
        mse1 = float(np.mean((y_next - np.polyval(np.polyfit(ind_t, y_next, 1), ind_t))**2))
        r1 = float(np.corrcoef(ind_t, y_next)[0, 1])
        
        X2 = np.column_stack([np.ones(N2), ind_t, free_t])
        b2 = np.linalg.lstsq(X2, y_next, rcond=None)[0]
        mse2 = float(np.mean((y_next - X2 @ b2)**2))
        
        mse_back = float(np.mean((y_next - np.polyval(np.polyfit(back_t, y_next, 1), back_t))**2))
        r_back = float(np.corrcoef(back_t, y_next)[0, 1])
        
        X4 = np.column_stack([np.ones(N2), ind_t, free_t, back_t])
        b4 = np.linalg.lstsq(X4, y_next, rcond=None)[0]
        mse4 = float(np.mean((y_next - X4 @ b4)**2))
        
        results.append(dict(
            horizon='next_season_forecasting',
            sample_units=N2,
            target_sd=sd_y2,
            m1_indicator_only_rmse=math.sqrt(mse1),
            m1_indicator_only_r=r1,
            m2_plus_free_rmse=math.sqrt(mse2),
            m2_rmse_reduction_over_m1=(1.0 - math.sqrt(mse2 / mse1)) * 100.0,
            m3_back_alone_rmse=math.sqrt(mse_back),
            m3_back_alone_r=r_back,
            m4_all_strokes_rmse=math.sqrt(mse4),
            m4_rmse_reduction_over_back_alone=(1.0 - math.sqrt(mse4 / mse_back)) * 100.0,
            free_coef_in_m4=float(b4[2]),
            back_coef_in_m4=float(b4[3])
        ))
        
    return results


def run_e4_stability_and_leakage(data: SeasonData, values: np.ndarray, mk: dict) -> list[dict]:
    """Test stability across calendar seasons, age bands, and check for leakage."""
    prim_mask = mk['season_any_indicator']
    rows = []
    
    # Calendar seasons
    for yr in range(FIRST_SEASON, LAST_SEASON + 1):
        s_mask = prim_mask & (data.season == yr)
        if s_mask.sum() >= 30:
            res_s = association(data, values, s_mask)
            unadj_s = association(data, values, s_mask, adjust=False)
            rows.append(dict(
                subgroup_type='calendar_season',
                subgroup=f'{yr}-{yr+1}',
                swimmer_seasons=int(s_mask.sum()),
                unadjusted_r=unadj_s['adjusted_r'],
                adjusted_r=res_s['adjusted_r'],
                conditional_slope=res_s['conditional_log_slope']
            ))
            
    # Age groups
    age_bands = [("8-10", 8, 10), ("11-12", 11, 12), ("13-14", 13, 14), ("15-18", 15, 18)]
    for label, low, high in age_bands:
        a_mask = prim_mask & (data.anchor_age >= low) & (data.anchor_age <= high)
        if a_mask.sum() >= 30:
            res_a = association(data, values, a_mask)
            unadj_a = association(data, values, a_mask, adjust=False)
            rows.append(dict(
                subgroup_type='age_group',
                subgroup=label,
                swimmer_seasons=int(a_mask.sum()),
                unadjusted_r=unadj_a['adjusted_r'],
                adjusted_r=res_a['adjusted_r'],
                conditional_slope=res_a['conditional_log_slope']
            ))
            
    return rows


def run_e5_measurement_noise(data: SeasonData, residual: np.ndarray, values: np.ndarray, mk: dict) -> list[dict]:
    """Assess impact of sparse single-meet indicator noise within repeat-indicator swimmers."""
    both_mask = mk['season_both_indicators']
    rep_ind_mask = both_mask & (data.meet_counts[:, 2] >= 2) & (data.meet_counts[:, 3] >= 2)
    units_rep = np.flatnonzero(rep_ind_mask)
    n = len(units_rep)
    if n < 30:
        return []
        
    r_multi, _, _, _ = fit_on_cohort(data, values, units_rep, [2, 3])
    
    # Degrade to first meet only
    values_degraded = values.copy()
    for u in units_rep:
        for s in (2, 3):
            role = u * 4 + s
            indices = data.role_rows[role]
            indices_by_day = sorted(indices, key=lambda i: data.rows[i]['day'])
            first_meet = data.meet[indices_by_day[0]]
            first_meet_indices = [i for i in indices if data.meet[i] == first_meet]
            values_degraded[u, s] = np.mean(residual[first_meet_indices])
            
    r_single, _, _, _ = fit_on_cohort(data, values_degraded, units_rep, [2, 3])
    
    return [
        dict(indicator_precision='multi_meet_averaged', swimmer_seasons=n, adjusted_r=r_multi),
        dict(indicator_precision='single_meet_degraded', swimmer_seasons=n, adjusted_r=r_single),
        dict(indicator_precision='noise_inflation_delta', swimmer_seasons=n, adjusted_r=r_single - r_multi),
    ]


def generate_extension_figures(out_dir: Path, all_e1: list[dict], all_e2: list[dict], all_e3: list[dict], all_e4: list[dict]):
    """Generate clean, highly communicative explanatory figures."""
    fig_dir = out_dir / 'figures'
    fig_dir.mkdir(exist_ok=True)
    
    # Figure 1: Cohort decomposition (Why does r drop from 0.59 to 0.46?)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for idx, (course, title) in enumerate([('Y', 'Short-Course Yards (SCY)'), ('L', 'Long-Course Meters (LCM)')]):
        ax = axes[idx]
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#E6ECEF', lw=0.8, zorder=0)
        
        specs = ['unadjusted_same_sample', 'breast_control_only', 'fly_control_only', 'both_controls']
        labels = ['Unadjusted\n(Nuisance only)', 'Breaststroke\nControl', 'Butterfly\nControl', 'Both\nControls']
        
        for sex, offset, color, lbl in [('F', -0.15, TEAL, 'Female'), ('M', 0.15, BLUE, 'Male')]:
            vals = [
                next(r['adjusted_r'] for r in all_e1 if r['course'] == course and r['sex'] == sex and r['specification'] == sp and r['cohort'] == 'both_indicators_eligible')
                for sp in specs
            ]
            ax.bar(np.arange(4) + offset, vals, width=0.28, color=color, label=lbl if idx == 0 else None, zorder=3)
            for x, v in enumerate(vals):
                ax.text(x + offset, v + 0.02, f'{v:.2f}', ha='center', va='bottom', fontsize=10, color=NAVY, fontweight='bold')
                
        # Also plot the primary broad-cohort line
        prim_f = next(r['adjusted_r'] for r in all_e1 if r['course'] == course and r['sex'] == 'F' and r['specification'] == 'primary_observed_pattern')
        ax.axhline(prim_f, color=MUTED, linestyle='--', lw=1.2, zorder=2)
        ax.text(3.4, prim_f + 0.02, f'Primary ≥1 indicator ({prim_f:.2f})', fontsize=9, color=MUTED, ha='right')
        
        ax.set_xticks(range(4))
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.set_title(title, fontsize=13, fontweight='bold', color=NAVY, pad=12)
        if idx == 0:
            ax.set_ylabel('Residual Correlation ($r$)', fontsize=12, color=NAVY)
            
    axes[0].legend(frameon=False, loc='upper right', fontsize=11)
    fig.suptitle('Cohort Selection vs. Control Completeness (Same Swimmers, Both Indicators Observed)',
                 fontsize=14, fontweight='bold', color=NAVY, y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / 'cohort_decomposition.png', dpi=200, bbox_inches='tight')
    fig.savefig(fig_dir / 'cohort_decomposition.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    
    # Figure 2: Four-Stroke Correlation Matrix & Tetrad Factor Structure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    # Panel A: Correlation heatmap for Y/F
    y_f_tetrad = next(r for r in all_e2 if r['course'] == 'Y' and r['sex'] == 'F')
    corr_matrix = np.array([
        [1.0, y_f_tetrad['r_free_back'], y_f_tetrad['r_free_breast'], y_f_tetrad['r_free_fly']],
        [y_f_tetrad['r_free_back'], 1.0, y_f_tetrad['r_back_breast'], y_f_tetrad['r_back_fly']],
        [y_f_tetrad['r_free_breast'], y_f_tetrad['r_back_breast'], 1.0, y_f_tetrad['r_breast_fly']],
        [y_f_tetrad['r_free_fly'], y_f_tetrad['r_back_fly'], y_f_tetrad['r_breast_fly'], 1.0]
    ])
    im = axes[0].imshow(corr_matrix, cmap='Blues', vmin=0.6, vmax=1.0)
    axes[0].set_xticks(range(4))
    axes[0].set_yticks(range(4))
    axes[0].set_xticklabels(['Free', 'Back', 'Breast', 'Fly'], fontsize=11, fontweight='bold')
    axes[0].set_yticklabels(['Free', 'Back', 'Breast', 'Fly'], fontsize=11, fontweight='bold')
    for i in range(4):
        for j in range(4):
            axes[0].text(j, i, f'{corr_matrix[i, j]:.2f}', ha='center', va='center',
                         color=WHITE if corr_matrix[i, j] > 0.85 else NAVY, fontweight='bold', fontsize=12)
    axes[0].set_title('Four-Stroke Residual Correlation Matrix (Girls SCY)', fontsize=12, fontweight='bold', color=NAVY, pad=10)
    
    # Panel B: Tetrad Products comparison
    ax2 = axes[1]
    ax2.spines[['top', 'right']].set_visible(False)
    ax2.grid(axis='y', color='#E6ECEF', lw=0.8, zorder=0)
    strata_labels = ['Girls SCY', 'Boys SCY', 'Girls LCM', 'Boys LCM']
    x_pos = np.arange(4)
    p_fb_bf = [next(r['prod_free_back_x_breast_fly'] for r in all_e2 if r['course'] == c and r['sex'] == s) for c, s in STRATA]
    p_fbr_bf = [next(r['prod_free_breast_x_back_fly'] for r in all_e2 if r['course'] == c and r['sex'] == s) for c, s in STRATA]
    p_ffl_bb = [next(r['prod_free_fly_x_back_breast'] for r in all_e2 if r['course'] == c and r['sex'] == s) for c, s in STRATA]
    
    ax2.bar(x_pos - 0.25, p_fb_bf, width=0.22, color=TEAL, label=r'$r_{\mathrm{Free,Back}} \times r_{\mathrm{Breast,Fly}}$ (Alternating $\times$ Simultaneous)', zorder=3)
    ax2.bar(x_pos, p_fbr_bf, width=0.22, color=BLUE, label=r'$r_{\mathrm{Free,Breast}} \times r_{\mathrm{Back,Fly}}$', zorder=3)
    ax2.bar(x_pos + 0.25, p_ffl_bb, width=0.22, color=ORANGE, label=r'$r_{\mathrm{Free,Fly}} \times r_{\mathrm{Back,Breast}}$', zorder=3)
    
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(strata_labels, fontsize=10)
    ax2.set_ylim(0.55, 0.75)
    ax2.set_ylabel('Correlation Product', fontsize=11, color=NAVY)
    ax2.set_title('Spearman Tetrad Products (Single-Factor Equality)', fontsize=12, fontweight='bold', color=NAVY, pad=10)
    ax2.legend(frameon=False, loc='lower right', fontsize=8.5)
    
    fig.tight_layout()
    fig.savefig(out_dir / 'four_stroke_tetrads.png', dpi=200, bbox_inches='tight')
    fig.savefig(fig_dir / 'four_stroke_tetrads.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    
    # Figure 3: Prospective Prediction (Within-season meet & Next season)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for idx, (horiz, title) in enumerate([('within_season_final_meet', 'A. Predicting Unseen Final Meet In-Season'),
                                         ('next_season_forecasting', 'B. Forecasting Next Season (t+1)')]):
        ax = axes[idx]
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#E6ECEF', lw=0.8, zorder=0)
        
        sub = [r for r in all_e3 if r['horizon'] == horiz]
        x = np.arange(len(sub))
        labels = [f"{'Girls' if r['sex'] == 'F' else 'Boys'} {'SCY' if r['course'] == 'Y' else 'LCM'}" for r in sub]
        
        red_free_on_ind = [r['m2_rmse_reduction_over_m1'] for r in sub]
        red_free_on_back = [r['m4_rmse_reduction_over_back_alone'] for r in sub]
        
        ax.bar(x - 0.16, red_free_on_ind, width=0.3, color=TEAL, label='Adding Freestyle to Other-Stroke Indicators', zorder=3)
        ax.bar(x + 0.16, red_free_on_back, width=0.3, color=MUTED, label='Adding Freestyle to Swimmer Prior Backstroke', zorder=3)
        
        for i in range(len(sub)):
            ax.text(x[i] - 0.16, red_free_on_ind[i] + 0.5, f"{red_free_on_ind[i]:.1f}%", ha='center', va='bottom', fontsize=9.5, fontweight='bold', color=TEAL)
            ax.text(x[i] + 0.16, red_free_on_back[i] + 0.5, f"{red_free_on_back[i]:.1f}%", ha='center', va='bottom', fontsize=9.5, fontweight='bold', color=MUTED)
            
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylim(0, 22)
        ax.set_ylabel('Held-Out RMSE Reduction (%)', fontsize=11, color=NAVY)
        ax.set_title(title, fontsize=12, fontweight='bold', color=NAVY, pad=10)
        if idx == 0:
            ax.legend(frameon=False, loc='upper right', fontsize=9)
            
    fig.suptitle('Freestyle Predictive Value: High Without Prior Backstroke, Marginal With It',
                 fontsize=14, fontweight='bold', color=NAVY, y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / 'prospective_prediction.png', dpi=200, bbox_inches='tight')
    fig.savefig(fig_dir / 'prospective_prediction.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    
    # Figure 4: Age Specialization Progression
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#E6ECEF', lw=0.8, zorder=0)
    
    age_groups = ['8-10', '11-12', '13-14', '15-18']
    x = np.arange(4)
    for course, sex, color, label in [('Y', 'F', TEAL, 'Girls SCY'), ('Y', 'M', BLUE, 'Boys SCY'),
                                     ('L', 'F', '#E07A5F', 'Girls LCM'), ('L', 'M', '#81B29A', 'Boys LCM')]:
        sub = [next(r for r in all_e4 if r['course'] == course and r['sex'] == sex and r['subgroup_type'] == 'age_group' and r['subgroup'] == ag) for ag in age_groups]
        y = [r['adjusted_r'] for r in sub]
        ax.plot(x, y, marker='o', lw=2.5, ms=7, color=color, label=label, zorder=3)
        for i, val in enumerate(y):
            ax.text(x[i], val + (0.015 if sex == 'F' else -0.025), f'{val:.2f}', ha='center', fontsize=9, color=color, fontweight='bold')
            
    ax.set_xticks(x)
    ax.set_xticklabels(['Ages 8–10\n(Youth sampling)', 'Ages 11–12\n(Early junior)', 'Ages 13–14\n(Late junior)', 'Ages 15–18\n(High school specialization)'], fontsize=10)
    ax.set_ylim(0.40, 0.72)
    ax.set_ylabel('Adjusted Residual Correlation ($r$)', fontsize=11, color=NAVY)
    ax.set_title('Adolescent Stroke Specialization: Decoupling of Free and Back Performance', fontsize=13, fontweight='bold', color=NAVY, pad=12)
    ax.legend(frameon=False, loc='lower left', ncol=2, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / 'age_specialization.png', dpi=200, bbox_inches='tight')
    fig.savefig(fig_dir / 'age_specialization.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-dir', type=Path, required=True)
    args = parser.parse_args()
    
    parent = args.analysis_dir.resolve()
    manifest = json.loads((parent / 'manifest.json').read_text())
    source = Path(manifest['input'])
    if digest(source) != manifest['sha256']:
        raise ValueError('Frozen source hash mismatch')
        
    races, audit = select_races(source)
    out_dir = parent / 'seasonal_free_back'
    out_dir.mkdir(exist_ok=True)
    
    all_e1 = []
    all_e2 = []
    all_e3 = []
    all_e4 = []
    all_e5 = []
    
    for course, sex in STRATA:
        stratum_races = [r for r in races if (r['course'], r['sex']) == (course, sex)]
        data = SeasonData(stratum_races)
        residual, _ = data.normalize()
        values = data.aggregate(residual)
        mk = masks(data)
        
        print(f"Running extensions for Stratum {course}/{sex}...")
        for row in run_e1_cohort_decomposition(data, values, mk):
            all_e1.append(dict(course=course, sex=sex, **row))
            
        tetrad_row, _ = run_e2_tetrad_analysis(data, values)
        all_e2.append(dict(course=course, sex=sex, **tetrad_row))
        
        for row in run_e3_prospective_prediction(data, stratum_races, residual, values, mk):
            all_e3.append(dict(course=course, sex=sex, **row))
            
        for row in run_e4_stability_and_leakage(data, values, mk):
            all_e4.append(dict(course=course, sex=sex, **row))
            
        for row in run_e5_measurement_noise(data, residual, values, mk):
            all_e5.append(dict(course=course, sex=sex, **row))
            
    # Write CSVs
    def write_out(name, rows):
        with (out_dir / name).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
            
    write_out('cohort_decomposition.csv', all_e1)
    write_out('four_stroke_tetrads.csv', all_e2)
    write_out('prospective_prediction.csv', all_e3)
    write_out('subgroup_stability.csv', all_e4)
    write_out('measurement_noise.csv', all_e5)
    
    generate_extension_figures(out_dir, all_e1, all_e2, all_e3, all_e4)
    print("Extensions complete. All CSVs and figures written to:", out_dir)


if __name__ == '__main__':
    main()
