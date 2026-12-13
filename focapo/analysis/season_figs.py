"""
Talk figures for the season weeks run with the paper's exact settings (tools/season_batch.sh).
Reads results/season_paper/, writes results/talk_figs/{s1,s2,s3}_*.{png,pdf}.
Style matches the paper figures (med_scale_case_study/focapo_figures.py).
  s1  weekly fleet profit: individual vs GNE coalition vs central planner
  s2  weekly renewable curtailment: individual vs GNE coalition
  s3  heatwave peak day (2025-06-24): RT price and aggregate grid import
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R, OUT = ROOT / 'results/season_paper', ROOT / 'results/talk_figs'
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 16, 'axes.labelsize': 17,
    'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 15,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': '0.9', 'axes.axisbelow': True,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})
C_IND, C_GNE, C_CEN, C_LMIN, C_HOT = '#1f5f8b', '#e07b1a', '#8c959d', '#c0392b', '#f4d6cf'

WEEKS = [('2024-04-15', 'Spring\nApr 15–21, 2024'),
         ('2024-07-08', 'Summer (paper)\nJul 8–14, 2024'),
         ('2024-10-14', 'Fall\nOct 14–20, 2024'),
         ('2025-01-13', 'Winter\nJan 13–19, 2025'),
         ('2025-06-23', 'Heatwave\nJun 23–29, 2025')]


def total(scen, week):
    for r in csv.DictReader(open(R / f'{scen}_{week}/financials.csv')):
        if r['agent'] == 'TOTAL':
            return {k: float(v) for k, v in r.items() if k != 'agent'}


def save(fig, name):
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=200)
    plt.close(fig)


T = {s: [total(s, w) for w, _ in WEEKS] for s in ('individual', 'gne', 'central')}
x = np.arange(len(WEEKS))
labels = [l for _, l in WEEKS]

# s1 ── weekly profit
ind = np.array([t['net_profit_$'] for t in T['individual']]) / 1e3
gne = np.array([t['net_profit_$'] for t in T['gne']]) / 1e3
cen = np.array([t['net_profit_$'] for t in T['central']]) / 1e3
fig, ax = plt.subplots(figsize=(12, 5.6))
bw = 0.26
ax.bar(x - bw, ind, bw, color=C_IND, edgecolor='white', lw=1.5, label='Individual')
ax.bar(x, gne, bw, color=C_GNE, edgecolor='white', lw=1.5, label='GNE coalition')
ax.bar(x + bw, cen, bw, color=C_CEN, edgecolor='white', lw=1.5, label='Central planner')
ax.axhline(0, color='0.3', lw=1)
for i in range(len(x)):
    gain = (gne[i] - ind[i]) * 1e3
    txt = f'+{100 * gain / (ind[i] * 1e3):.0f}%' if ind[i] > 0 else f'+${gain:,.0f}'
    ax.text(x[i], max(gne[i], 0) + 0.25, txt, ha='center', va='bottom',
            fontsize=16, fontweight='bold', color='0.15')
ax.set_xticks(x, labels)
ax.set_ylabel('Fleet profit [$ thousand / week]')
ax.set_ylim(min(ind.min(), 0) - 0.6, max(gne.max(), cen.max()) + 1.3)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.12), ncol=3)
save(fig, 's1_season_profit')

# s2 ── weekly curtailment
ci = np.array([t['curtail_kwh'] for t in T['individual']]) / 1e3
cg = np.array([t['curtail_kwh'] for t in T['gne']]) / 1e3
fig, ax = plt.subplots(figsize=(12, 5.6))
bw = 0.36
ax.bar(x - bw / 2, ci, bw, color=C_IND, edgecolor='white', lw=1.5, label='Individual')
ax.bar(x + bw / 2, cg, bw, color=C_GNE, edgecolor='white', lw=1.5, label='GNE coalition')
for i in range(len(x)):
    ax.text(x[i] + bw / 2, cg[i] + 0.3, f'−{100 * (1 - cg[i] / ci[i]):.0f}%', ha='center',
            va='bottom', fontsize=16, fontweight='bold', color='0.15')
ax.set_xticks(x, labels)
ax.set_ylabel('Renewable curtailment\n[MWh / week]')
ax.set_ylim(0, ci.max() * 1.12)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.12), ncol=2)
save(fig, 's2_season_curtailment')

# s3 ── heatwave peak day
D = 1                                           # day index in the week starting 2025-06-23
zg = np.load(R / 'gne_2025-06-23/results.npz')
zi = np.load(R / 'individual_2025-06-23/results.npz')
price = zg['lmp_rt'][D]
assert np.allclose(price, zi['lmp_rt'][D])
agg_g, agg_i = zg['p_net'][D].sum(axis=1), zi['p_net'][D].sum(axis=1)
t = np.arange(288) / 12
hot = price > 1000
fig, (ax, bx) = plt.subplots(2, 1, figsize=(12, 6.6), sharex=True, height_ratios=[1, 1.4])
idx = np.flatnonzero(hot)                       # shade each contiguous run of hot steps
runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
for a in (ax, bx):
    for r in runs:
        a.axvspan(t[r[0]], t[r[-1]] + 1 / 12, color=C_HOT, lw=0, zorder=0)
ax.step(t, price, where='post', color='0.2', lw=1.3)
ax.set_ylabel('RT price\n[$/MWh]')
main = max(runs, key=len)
ax.text(t[main[0]] - 0.25, price.max() * 0.9, 'shaded: price > $1,000/MWh', ha='right',
        va='top', fontsize=15, color=C_LMIN)
bx.step(t, agg_i, where='post', color=C_IND, lw=1.6, label='Individual (sum of 6 units)')
bx.step(t, agg_g, where='post', color=C_GNE, lw=1.6, label='GNE coalition')
bx.axhline(100, color=C_LMIN, ls='--', lw=1.2, label='$L_{\\min}$ = 100 kW')
bx.set_ylabel('Grid import [kW]')
bx.set_xlabel('Hour of day (Tue Jun 24, 2025)')
bx.set_xlim(0, 24)
bx.set_xticks(range(0, 25, 3))
bx.legend(loc='upper left', ncol=3, bbox_to_anchor=(0, 1.02))
bx.set_ylim(0, max(agg_i.max(), agg_g.max()) * 1.25)
save(fig, 's3_heatwave_day')

# numbers behind the figures, for the speaker notes
print('profit $k  ind', ind.round(2), ' gne', gne.round(2), ' cen', cen.round(2))
print('curt MWh   ind', ci.round(2), ' gne', cg.round(2))
dt = 1 / 12
print(f'heatwave day: hot steps {hot.sum()}, max price {price.max():.0f}; '
      f'mean import in hot steps ind {agg_i[hot].mean():.0f} kW, gne {agg_g[hot].mean():.0f} kW; '
      f'cost in hot steps ind ${(price[hot] / 1e3 * agg_i[hot] * dt).sum():.0f}, '
      f'gne ${(price[hot] / 1e3 * agg_g[hot] * dt).sum():.0f}; gne zero-import hot steps '
      f'{(agg_g[hot] < 1e-3).sum()}')
