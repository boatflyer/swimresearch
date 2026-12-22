"""Build a 15–20 minute stroke-correlation talk from a frozen analysis.

Creates PowerPoint, PDF, standalone figures, and slide-by-slide speaker notes.
Run with .venv-presentation/bin/python; no names or individual records exported.
"""
from __future__ import annotations

import csv
import subprocess
import argparse
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colors import LogNorm
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph

from swimresearch.research_storage import ROOT
DATA = ROOT / 'output/illinois_official_rerun_2026_10_01'
OUT = DATA / 'presentation'
FIG = OUT / 'figures'
NAVY = '#122C42'
TEAL = '#007F86'
BLUE = '#4376AA'
ORANGE = '#C17B38'
MUTED = '#586A78'
LIGHT = '#EDF3F5'
WHITE = '#FFFFFF'
STROKES = ('free', 'back', 'breast', 'fly')
LABELS = {'free': 'Freestyle', 'back': 'Backstroke', 'breast': 'Breaststroke', 'fly': 'Butterfly'}
PAIRS = [('free', 'back'), ('free', 'breast'), ('free', 'fly'), ('back', 'breast'), ('back', 'fly'), ('breast', 'fly')]


def read_results(path):
    text_fields = {'analysis', 'course', 'sex', 'stroke_a', 'stroke_b', 'metric'}
    with path.open(newline='') as stream:
        return [{k: v if k in text_fields or v == '' else float(v)
                 for k, v in row.items()} for row in csv.DictReader(stream)]


def key(row):
    return tuple(row[k] for k in ('analysis', 'course', 'sex', 'stroke_a', 'stroke_b', 'metric'))


def ptext(value):
    return f'{value:.1e}' if value < .0001 else f'{value:.4f}'


def style_axes(ax):
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color('#CBD6DB')
    ax.tick_params(axis='both', length=0, colors=MUTED, labelsize=12)
    ax.grid(axis='x', color='#E6ECEF', lw=.8, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    # The PGF backend typesets chart labels and numbers using the existing LaTeX.
    pdf = FIG / f'{name}.pdf'
    fig.savefig(pdf, backend='pgf', facecolor='white', bbox_inches='tight')
    subprocess.run(['pdftocairo', '-png', '-singlefile', '-r', '210',
                    str(pdf), str(FIG / name)], check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    subprocess.run(['pdftocairo', '-svg', str(pdf), str(FIG / f'{name}.svg')],
                   check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    plt.close(fig)
    return FIG / f'{name}.png'


def figures(rows):
    plt.rcParams.update({'font.family': 'sans-serif', 'text.color': NAVY,
                         'axes.labelcolor': NAVY, 'axes.titleweight': 'bold',
                         'pgf.texsystem': 'pdflatex', 'pgf.rcfonts': False,
                         'pgf.preamble': r'\usepackage{lmodern,amsmath}\DeclareUnicodeCharacter{2212}{\ensuremath{-}}'})
    lookup = {key(row): row for row in rows}
    figs = {}
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.8))
    cmap = LinearSegmentedColormap.from_list('swimming', ['#F5F8F9', '#C4E3E3', TEAL, NAVY])
    for ax, (course, sex) in zip(axes, [('Y', 'F'), ('Y', 'M'), ('L', 'F'), ('L', 'M')]):
        matrix = np.eye(4)
        for a, b in PAIRS:
            row = lookup[('100_stroke', course, sex, a, b, 'paired_times')]
            i, j = STROKES.index(a), STROKES.index(b)
            matrix[i, j] = matrix[j, i] = row['rank_r']
        ax.imshow(matrix, vmin=0, vmax=1, cmap=cmap)
        ax.set_title(f"{'SCY' if course == 'Y' else 'LCM'} · {'Female' if sex == 'F' else 'Male'}", fontsize=14, pad=14)
        ax.set_xticks(range(4), ['Free', 'Back', 'Breast', 'Fly'], rotation=45, ha='right')
        ax.set_yticks(range(4), ['Free', 'Back', 'Breast', 'Fly'])
        ax.tick_params(length=0, labelsize=11)
        ax.spines[:].set_visible(False)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, '1' if i == j else f'{matrix[i,j]:.2f}',
                        ha='center', va='center', color=WHITE, fontsize=12,
                        fontweight='bold' if i == j else 'normal')
    fig.subplots_adjust(wspace=.45)
    fig.text(.5, .01, 'Darker shading = stronger relationship', ha='center', fontsize=12, color=MUTED)
    figs['stroke_heatmap'] = save(fig, 'stroke_heatmap')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), sharex=True)
    for ax, course in zip(axes, ('Y', 'L')):
        style_axes(ax)
        for i, (a, b) in enumerate(PAIRS):
            for sex, offset, color in [('F', -.12, TEAL), ('M', .12, BLUE)]:
                row = lookup[('100_stroke', course, sex, a, b, 'paired_times')]
                ax.errorbar(row['rank_r'], i + offset,
                            xerr=[[row['rank_r']-row['ci_low']], [row['ci_high']-row['rank_r']]],
                            fmt='o', color=color, lw=2, markersize=7,
                            label='Female' if sex == 'F' and i == 0 else 'Male' if i == 0 else None)
        ax.set_yticks(range(6), [f'{a.title()} / {b.title()}' for a, b in PAIRS])
        ax.invert_yaxis(); ax.set_xlim(0, 1)
        ax.set_xticks([0,.2,.4,.6,.8,1])
        ax.set_xlabel(r'Within-group rank correlation ($r$)', fontsize=12)
        ax.set_title('Short-course yards' if course == 'Y' else 'Long-course meters', fontsize=15, pad=16)
    axes[1].legend(frameon=False, loc='lower left')
    fig.tight_layout(w_pad=3)
    figs['stroke_forest'] = save(fig, 'stroke_forest')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), sharex=True)
    for ax, course in zip(axes, ('Y', 'L')):
        style_axes(ax)
        for i, (a, b) in enumerate(PAIRS):
            for sex, offset in [('F', -.13), ('M', .13)]:
                row = lookup[('100_stroke', course, sex, a, b, 'paired_times')]
                yy = i + offset
                ax.plot([row['leave_year_out_r_min'], row['leave_year_out_r_max']], [yy, yy],
                        color='#8DA6B0', lw=5, solid_capstyle='round',
                        label='Year-omission range' if i==0 and sex=='F' else None)
                ax.plot(row['rank_r'], yy, 'o', color=TEAL, ms=6,
                        label='Primary estimate' if i==0 and sex=='F' else None)
                ax.plot(row['minimum_16_rank_r'], yy, 'D', color=ORANGE, ms=5,
                        label='Minimum group size 16' if i==0 and sex=='F' else None)
        ax.set_yticks([i+o for i in range(6) for o in [-.13,.13]],
                      [f'{a.title()}/{b.title()} · {sex}' for a,b in PAIRS for sex in ['F','M']], fontsize=10)
        ax.invert_yaxis(); ax.set_xlim(.5,.95)
        ax.set_xticks([.5,.6,.7,.8,.9])
        ax.set_xlabel(r'Within-group rank correlation ($r$)', fontsize=12)
        ax.set_title('Short-course yards' if course=='Y' else 'Long-course meters', fontsize=15, pad=16)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,frameon=False,loc='lower center',ncol=3,fontsize=11)
    fig.tight_layout(w_pad=3,rect=(0,.08,1,1))
    figs['stroke_robustness'] = save(fig, 'stroke_robustness')

    coords=np.load(OUT/'calculations/rank_coordinates.npz')
    x,y=coords['stroke_x'],coords['stroke_y']
    density_cmap=LinearSegmentedColormap.from_list('rank_density',['#DDEBED','#75B9BD',TEAL,NAVY])
    fig,ax=plt.subplots(figsize=(11.8,4.4))
    _,_,_,cloud=ax.hist2d(x,y,bins=28,range=[[-.5,.5],[-.5,.5]],cmin=1,
                         norm=LogNorm(),cmap=density_cmap)
    ax.axvline(0,color='#ABBCC4',lw=.8);ax.axhline(0,color='#ABBCC4',lw=.8)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color('#CBD6DB')
    ax.set_xlim(-.5,.5);ax.set_ylim(-.5,.5)
    ax.set_xticks([-.4,0,.4],['Faster','Group middle','Slower'])
    ax.set_yticks([-.4,0,.4],['Faster','Group middle','Slower'])
    ax.tick_params(length=0,labelsize=12,colors=MUTED)
    ax.set_xlabel('Centered rank of 100 freestyle time',fontsize=13,labelpad=10)
    ax.set_ylabel('Centered rank of 100 backstroke time',fontsize=13,labelpad=10)
    cb=fig.colorbar(cloud,ax=ax,fraction=.04,pad=.04)
    low,high=cloud.get_clim();cb.set_ticks([low,high]);cb.set_ticklabels(['Fewer swims','More swims'])
    cb.ax.tick_params(length=0,labelsize=11);cb.outline.set_visible(False)
    fig.tight_layout()
    figs['stroke_coordinates']=save(fig,'stroke_coordinates')

    diagnostic=np.load(OUT/'calculations/stroke_density_diagnostics.npz')
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.3),sharex=True,sharey=True)
    norm=LogNorm(vmin=1,vmax=max(diagnostic['observed'].max(),diagnostic['expected'].max()))
    for ax,field,title in zip(axes,['observed','expected'],['Observed pairings','Expected under within-group independence']):
        h=diagnostic[field]
        # Same rank support and binning; the second panel uses exact expected counts.
        cloud=ax.pcolormesh(diagnostic['edges'],diagnostic['edges'],np.ma.masked_less(h.T,1),
                            norm=norm,cmap=density_cmap,shading='flat')
        ax.axvline(0,color='#ABBCC4',lw=.8);ax.axhline(0,color='#ABBCC4',lw=.8)
        ax.set_aspect('equal');ax.set_xlim(-.5,.5);ax.set_ylim(-.5,.5)
        ax.set_xticks([-.4,0,.4]);ax.set_yticks([-.4,0,.4])
        ax.tick_params(length=0,labelsize=11,colors=MUTED)
        ax.set_xlabel(r'Freestyle rank ($x$)',fontsize=12)
        ax.set_title(title,fontsize=12,pad=12)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel(r'Backstroke rank ($y$)',fontsize=12)
    fig.subplots_adjust(left=.08,right=.86,bottom=.16,top=.84,wspace=.22)
    cb=fig.colorbar(cloud,cax=fig.add_axes([.89,.16,.017,.68]))
    cb.set_ticks([1,norm.vmax]);cb.set_ticklabels(['Fewer','More'])
    cb.ax.tick_params(length=0,labelsize=11);cb.outline.set_visible(False)
    figs['stroke_band_comparison']=save(fig,'stroke_band_comparison')
    return figs


def result_figures():
    """Audience-facing interpretations and the executed three-stroke extension."""
    parent = DATA / 'stroke_extensions'
    with (parent / 'quarter_agreement.csv').open() as stream:
        agreement = list(csv.DictReader(stream))
    with (parent / 'freestyle_adjusted.csv').open() as stream:
        partial = list(csv.DictReader(stream))
    lookup = {(r['course'], r['sex'], r['stroke_a'], r['stroke_b']): r for r in partial}
    figs = {}
    plt.rcParams.update({'font.family': 'sans-serif', 'text.color': NAVY,
                         'axes.labelcolor': NAVY, 'axes.titleweight': 'bold',
                         'pgf.texsystem': 'pdflatex', 'pgf.rcfonts': False,
                         'pgf.preamble': r'\usepackage{lmodern,amsmath}\DeclareUnicodeCharacter{2212}{\ensuremath{-}}'})
    fig, ax = plt.subplots(figsize=(11.8, 4.2))
    style_axes(ax)
    chosen = [next(r for r in agreement if (r['course'],r['sex'],r['stroke_a'],r['stroke_b'])
                   == (course,sex,'free','back')) for course,sex in [('Y','F'),('Y','M'),('L','F'),('L','M')]]
    for i, row in enumerate(chosen):
        observed, expected = 100*float(row['conditional_rate']), 100*float(row['matched_independence_rate'])
        ax.barh(i-.16, observed, height=.28, color=TEAL, label='Observed overlap' if i==0 else None)
        ax.barh(i+.16, expected, height=.28, color='#B4C4CD', label='Independent pairing within peers' if i==0 else None)
        ax.text(observed+1.3,i-.16,rf'${observed:.0f}\%$',va='center',fontsize=17,color=TEAL)
        ax.text(expected+1.3,i+.16,rf'${expected:.0f}\%$',va='center',fontsize=15,color=MUTED)
    ax.set_yticks(range(4),['SCY · Female','SCY · Male','LCM · Female','LCM · Male'],fontsize=14)
    ax.invert_yaxis();ax.set_xlim(0,100)
    ax.set_xticks([0,25,50,75,100],[r'$0\%$',r'$25\%$',r'$50\%$',r'$75\%$',r'$100\%$'])
    ax.set_xlabel('Backstroke in the fastest quarter, among fastest-quarter freestyle performances',fontsize=12,labelpad=10)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,frameon=False,loc='lower center',ncol=2,fontsize=12)
    fig.tight_layout(rect=(0,.13,1,1))
    figs['top_quarter_overlap']=save(fig,'top_quarter_overlap')

    data=np.load(OUT/'calculations/rank_coordinates.npz');x,y=data['stroke_x'],data['stroke_y']
    # Include the same boundary ranks as the <= 0.25 agreement definition.
    xi=np.searchsorted([-.25,0,.25],x,side='left');yi=np.searchsorted([-.25,0,.25],y,side='left')
    counts=np.zeros((4,4),int);np.add.at(counts,(xi,yi),1)
    proportions=100*counts/counts.sum(1,keepdims=True)
    fig,ax=plt.subplots(figsize=(11.8,4.2));style_axes(ax);ax.grid(False)
    starts=np.zeros(4)
    for k,(color,label) in enumerate(zip([NAVY,TEAL,'#83BFC2','#DDEBED'],['Fastest quarter','Second quarter','Third quarter','Slowest quarter'])):
        ax.barh(range(4),proportions[:,k],left=starts,height=.57,color=color,label=label)
        for i,v in enumerate(proportions[:,k]):
            if v>=6:ax.text(starts[i]+v/2,i,rf'${v:.0f}\%$',ha='center',va='center',fontsize=14,color='white' if k<2 else NAVY)
        starts+=proportions[:,k]
    ax.set_yticks(range(4),['Fastest quarter in free','Second quarter in free','Third quarter in free','Slowest quarter in free'],fontsize=13)
    ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xticks([0,25,50,75,100],[r'$0\%$',r'$25\%$',r'$50\%$',r'$75\%$',r'$100\%$'])
    ax.set_xlabel('Where those same performances rank in backstroke',fontsize=13,labelpad=10)
    ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,-.35),ncol=4,fontsize=11)
    fig.tight_layout()
    figs['quarter_distribution']=save(fig,'quarter_distribution')
    (OUT/'calculations/quarter_distribution.json').write_text(json.dumps({'sample':'Female SCY 100 free/back','counts':counts.tolist(),'proportions':(proportions/100).tolist(),'fast_free_fast_half_back_rate':float((counts[0,0]+counts[0,1])/counts[0].sum()),'definition':'Centered-rank bins: q <= -.25; -.25 < q <= 0; 0 < q <= .25; q > .25. Discrete ranks and ties produce approximate quarters.'},indent=2)+'\n')

    fig,ax=plt.subplots(figsize=(11.8,4.2));style_axes(ax)
    selected=[lookup[(c,s,'back','fly')] for c,s in [('Y','F'),('Y','M'),('L','F'),('L','M')]]
    for i,row in enumerate(selected):
        before,after=float(row['unadjusted_same_sample_r']),float(row['partial_r'])
        ax.plot([after,before],[i,i],color='#C9D5DC',lw=3)
        ax.plot(before,i,'o',color='#8A9EAA',ms=10,label='Observed back/fly ranks' if i==0 else None)
        ax.errorbar(after,i,xerr=[[after-float(row['ci_low'])],[float(row['ci_high'])-after]],fmt='o',color=TEAL,lw=2,ms=9,label='Residual ranks after freestyle regression (95% CI)' if i==0 else None)
        ax.text(before+.025,i+.18,rf'${before:.2f}$',fontsize=14,color=MUTED)
        ax.text(after-.04,i-.28,rf'${after:.2f}$',fontsize=14,color=TEAL)
    ax.set_yticks(range(4),['SCY · Female','SCY · Male','LCM · Female','LCM · Male'],fontsize=14)
    ax.set_ylim(3.6,-.6);ax.set_xlim(0,1);ax.set_xticks([0,.2,.4,.6,.8,1]);ax.set_xlabel(r'Backstroke–butterfly rank correlation ($r$)',fontsize=13)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,frameon=False,loc='lower center',ncol=2,fontsize=11)
    fig.tight_layout(rect=(0,.13,1,1))
    figs['back_fly_adjusted']=save(fig,'back_fly_adjusted')

    fig,axes=plt.subplots(1,2,figsize=(12,4.6),sharex=True)
    for ax,course in zip(axes,['Y','L']):
        style_axes(ax)
        for i,(a,b) in enumerate([('back','breast'),('back','fly'),('breast','fly')]):
            for sex,offset,color in [('F',-.13,TEAL),('M',.13,BLUE)]:
                row=lookup[(course,sex,a,b)];r=float(row['partial_r'])
                ax.errorbar(r,i+offset,xerr=[[r-float(row['ci_low'])],[float(row['ci_high'])-r]],fmt='o',lw=2,ms=8,color=color,label='Female' if i==0 and sex=='F' else 'Male' if i==0 else None)
        ax.axvline(0,color=MUTED,lw=1)
        ax.set_yticks(range(3),['Back / Breast','Back / Fly','Breast / Fly'],fontsize=13)
        ax.invert_yaxis();ax.set_xlim(-.04,.6);ax.set_xticks([0,.2,.4,.6])
        ax.set_xlabel(r'Rank correlation after freestyle adjustment ($r_{XY\mid Z}$)',fontsize=11)
        ax.set_title('Short-course yards' if course=='Y' else 'Long-course meters',fontsize=15,pad=15)
    handles,labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,labels,frameon=False,loc='lower center',ncol=2)
    fig.tight_layout(w_pad=3,rect=(0,.1,1,1))
    figs['partial_forest']=save(fig,'partial_forest')
    return figs


def within_swimmer_figures():
    """Repeated-swimmer comparisons, with the same sample before and after."""
    data = list(csv.DictReader((DATA/'stroke_extensions/within_swimmer.csv').open()))
    lookup = {(r['course'],r['sex'],r['stroke_a'],r['stroke_b']):r for r in data}
    figs = {}
    plt.rcParams.update({'font.family':'sans-serif','text.color':NAVY,
                         'axes.labelcolor':NAVY,'axes.titleweight':'bold',
                         'pgf.texsystem':'pdflatex','pgf.rcfonts':False,
                         'pgf.preamble':r'\usepackage{lmodern,amsmath}\DeclareUnicodeCharacter{2212}{\ensuremath{-}}'})
    fig,ax=plt.subplots(figsize=(11.8,4.3));style_axes(ax)
    for i,(course,sex) in enumerate([('Y','F'),('Y','M'),('L','F'),('L','M')]):
        row=lookup[(course,sex,'free','back')]
        before,after=float(row['repeated_sample_r']),float(row['within_r'])
        ax.plot([after,before],[i,i],color='#C9D5DC',lw=3)
        ax.plot(before,i,'o',color='#8A9EAA',ms=10,label='Ranks before swimmer adjustment' if i==0 else None)
        ax.errorbar(after,i,xerr=[[after-float(row['ci_low'])],[float(row['ci_high'])-after]],fmt='o',color=TEAL,lw=2,ms=9,label='Departures from own average, with 95% CI' if i==0 else None)
        ax.text(before+.025,i+.19,rf'${before:.2f}$',fontsize=14,color=MUTED)
        ax.text(after-.04,i-.28,rf'${after:.2f}$',fontsize=14,color=TEAL)
    ax.set_yticks(range(4),['SCY · Female','SCY · Male','LCM · Female','LCM · Male'],fontsize=14)
    ax.set_ylim(3.6,-.6);ax.set_xlim(0,1);ax.set_xlabel(r'Freestyle–backstroke rank correlation ($r$)',fontsize=13)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,frameon=False,loc='lower center',ncol=2,fontsize=11)
    fig.tight_layout(rect=(0,.13,1,1));figs['within_free_back']=save(fig,'within_free_back')
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharex=True)
    for ax,course in zip(axes,['Y','L']):
        style_axes(ax)
        for i,(a,b) in enumerate(PAIRS):
            for sex,offset,color in [('F',-.13,TEAL),('M',.13,BLUE)]:
                row=lookup[(course,sex,a,b)];r=float(row['within_r'])
                ax.errorbar(r,i+offset,xerr=[[r-float(row['ci_low'])],[float(row['ci_high'])-r]],fmt='o',lw=2,ms=6,color=color,label='Female' if i==0 and sex=='F' else 'Male' if i==0 else None)
        ax.axvline(0,color=MUTED,lw=1)
        ax.set_yticks(range(6),['Free / Back','Free / Breast','Free / Fly','Back / Breast','Back / Fly','Breast / Fly'],fontsize=12)
        ax.invert_yaxis();ax.set_xlim(-.1,1.05)
        ax.set_xlabel(r"Correlation of departures from each swimmer's average ($r$)",fontsize=10)
        ax.set_title('Short-course yards' if course=='Y' else 'Long-course meters',fontsize=15,pad=15)
    handles,labels=axes[1].get_legend_handles_labels();fig.legend(handles,labels,frameon=False,loc='lower center',ncol=2)
    fig.tight_layout(w_pad=3,rect=(0,.1,1,1));figs['within_forest']=save(fig,'within_forest')
    return figs


def latex_equation(name, expression, color=TEAL):
    """Compile with the existing TeX installation; retain editable TeX sources."""
    folder = OUT / 'equations'
    folder.mkdir(exist_ok=True)
    source = folder / f'{name}.tex'
    source.write_text(
        '\\documentclass[border=2pt]{standalone}\n'
        '\\usepackage{amsmath,amssymb,xcolor}\n'
        '\\definecolor{swimteal}{HTML}{' + color.lstrip('#') + '}\n'
        '\\begin{document}\n'
        '\\color{swimteal}\\fontsize{34}{42}\\selectfont\n'
        '$\\displaystyle ' + expression + '$\n'
        '\\end{document}\n')
    subprocess.run(['pdflatex', '-no-shell-escape', '-interaction=nonstopmode',
                    '-halt-on-error', source.name], cwd=folder,
                   check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    subprocess.run(['pdftocairo', '-png', '-singlefile', '-r', '360',
                    str(folder / f'{name}.pdf'), str(folder / name)], check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return folder / f'{name}.png'


class Deck:
    """Draw from one layout definition into editable PowerPoint and matching PDF."""
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width = Inches(13.333333)
        self.prs.slide_height = Inches(7.5)
        self.pdf = canvas.Canvas(str(OUT / 'swimming_research.pdf'), pagesize=(960, 540))
        self.pdf.setTitle('Freestyle and Backstroke')
        self.prs.core_properties.title = 'Freestyle and Backstroke'
        self.prs.core_properties.subject = 'Official Illinois results, 2021–2026'
        self.prs.core_properties.author = 'Illinois Swimming Research'
        self.notes = []
        for name, filename in [('Lato', 'Lato-Regular.ttf'), ('Lato-Bold', 'Lato-Bold.ttf')]:
            pdfmetrics.registerFont(TTFont(name, '/usr/share/fonts/truetype/lato/' + filename))

    def rect(self, x, y, w, h, color, radius=False):
        shape = self.slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                                            Inches(x), Inches(y), Inches(w), Inches(h))
        shape.fill.solid(); shape.fill.fore_color.rgb = RGBColor.from_string(color[1:])
        shape.line.fill.background()
        self.pdf.setFillColor(HexColor(color))
        self.pdf.rect(x*72, 540-(y+h)*72, w*72, h*72, fill=1, stroke=0)

    def text(self, x, y, w, h, content, size=20, color=NAVY, bold=False):
        frame = self.slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
        frame.word_wrap = True
        frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
        for index, line in enumerate(content.split('\n')):
            paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
            paragraph.text = line
            paragraph.font.name = 'Lato'
            paragraph.font.size = Pt(size)
            paragraph.font.bold = bold
            paragraph.font.color.rgb = RGBColor.from_string(color[1:])
            paragraph.space_after = Pt(0 if getattr(self, 'match_pdf_text', False) else size*.22)
            if getattr(self, 'match_pdf_text', False):
                paragraph.line_spacing = Pt(size*1.18)
        style = ParagraphStyle('slide', fontName='Lato-Bold' if bold else 'Lato', fontSize=size,
                               leading=size*1.18, textColor=HexColor(color), spaceAfter=0)
        para = Paragraph(html.escape(content).replace('\n', '<br/>'), style)
        _, actual_height = para.wrap(w*72, h*72)
        if actual_height > h*72+3:
            raise ValueError(f'Text overflows slide {len(self.notes)}: {content[:70]} ({actual_height:.1f} > {h*72:.1f})')
        para.drawOn(self.pdf, x*72, 540-y*72-actual_height)

    def image(self, path, x, y, w, h):
        with Image.open(path) as im:
            aspect = im.width / im.height
        if w/h > aspect:
            actual_w, actual_h = h*aspect, h
        else:
            actual_w, actual_h = w, w/aspect
        x += (w-actual_w)/2; y += (h-actual_h)/2
        self.slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(actual_w), height=Inches(actual_h))
        self.pdf.drawImage(str(path), x*72, 540-(y+actual_h)*72, actual_w*72, actual_h*72)

    def equation(self, name, expression, x, y, w, h, color=TEAL):
        self.image(latex_equation(name, expression, color), x, y, w, h)

    def line(self, x1, y1, x2, y2, color=MUTED, width=2):
        shape = self.slide.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        shape.line.color.rgb = RGBColor.from_string(color[1:]); shape.line.width = Pt(width)
        self.pdf.setStrokeColor(HexColor(color)); self.pdf.setLineWidth(width)
        self.pdf.line(x1*72, 540-y1*72, x2*72, 540-y2*72)

    def new(self, title, kicker, notes, minutes, appendix=False):
        if self.notes:
            self.pdf.showPage()
        self.slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.slide.background.fill.solid(); self.slide.background.fill.fore_color.rgb = RGBColor(255,255,255)
        self.notes.append({'slide': len(self.notes)+1, 'title': title, 'minutes': minutes, 'appendix': appendix, 'notes': notes})
        self.slide.notes_slide.notes_text_frame.text = notes
        self.rect(.0, .0, 13.333333, .1, TEAL)
        self.text(.65, .38, 12.1, .28, kicker.upper(), size=11, color=TEAL, bold=True)
        self.text(.65, .88, 12.1, .8, title, size=29, bold=True)
        self.text(12.2, 7.11, .45, .26, f'{len(self.notes):02}', size=10, color=MUTED)

    def card(self, x, y, w, h, label, value, detail, color=TEAL):
        self.rect(x,y,w,h,LIGHT)
        self.text(x+.22,y+.18,w-.44,.35,label,size=12,color=MUTED,bold=True)
        self.text(x+.22,y+.72,w-.44,.75,value,size=36,color=color,bold=True)
        self.text(x+.22,y+1.65,w-.44,h-1.78,detail,size=17,color=MUTED)

    def table(self, x, y, widths, headings, rows, row_h=.34, size=11):
        total = sum(widths)
        self.rect(x,y,total,row_h+.1,NAVY)
        cursor=x
        for width, value in zip(widths,headings):
            self.text(cursor+.08,y+.07,width-.14,row_h-.02,value,size=size,color=WHITE,bold=True)
            cursor+=width
        yy=y+row_h+.1
        for index, values in enumerate(rows):
            self.rect(x,yy,total,row_h,LIGHT if index%2==0 else WHITE)
            cursor=x
            for width,value in zip(widths,values):
                self.text(cursor+.08,yy+.055,width-.14,row_h-.03,str(value),size=size)
                cursor+=width
            yy+=row_h

    def finish(self):
        self.prs.save(OUT / 'swimming_research.pptx')
        self.pdf.save()
        main_minutes = sum(item['minutes'] for item in self.notes if not item['appendix'])
        main_count=sum(not item['appendix'] for item in self.notes)
        appendix_count=sum(item['appendix'] for item in self.notes)
        notes = ['# Speaker notes: Freestyle and Backstroke', '',
                 f'Main talk: about {round(main_minutes)} minutes across {main_count} slides. Appendix: {appendix_count} reference slides.', '',
                 'PowerPoint includes these notes in its presenter-notes pane. PDF contains slides only.', '']
        for item in self.notes:
            timing = 'Appendix / optional' if item['appendix'] else f"{item['minutes']:.1f} minutes"
            notes.extend([f"## {item['slide']:02}. {item['title']}", '', timing, '', item['notes'], ''])
        (OUT / 'speaker_notes.md').write_text('\n'.join(notes))
        (OUT / 'slide_outline.json').write_text(json.dumps(self.notes,indent=2)+'\n')
        return main_minutes


def build(seasonal=False):
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True)
    if seasonal:
        from swimresearch.presentation.seasonal_research_presentation import build_slides
        build_slides(Deck(), DATA/'seasonal_free_back', OUT)
        return
    rows = read_results(DATA / 'significance.csv')
    collection = json.loads((ROOT / 'data/illinois_five_year/collection.json').read_text())
    figs = figures(rows)
    figs.update(result_figures())
    figs.update(within_swimmer_figures())
    from swimresearch.presentation.research_presentation_content import build_slides
    build_slides(Deck(), figs, rows, collection, OUT)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--analysis-dir',type=Path,default=DATA)
    parser.add_argument('--seasonal',action='store_true',help='Build the broader seasonal talk in its own output directory')
    args=parser.parse_args()
    DATA=args.analysis_dir.resolve()
    OUT=DATA/('seasonal_free_back/presentation' if args.seasonal else 'presentation')
    FIG=OUT/'figures'
    build(args.seasonal)
