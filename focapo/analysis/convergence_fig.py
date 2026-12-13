"""
Talk figure: MIQP-ADMM iterations per solve, GNE coalition, paper settings (tol 1 kW, max 300 it),
pooled over the 5 season weeks in results/season_paper.  Writes results/talk_figs/s5_convergence.*
  left : real-time GNE, one solve per 5-min step (5 weeks x 2016 steps)
  right: day-ahead GNE, one solve per day (5 weeks x 7 days)
Same style as analysis/season_figs.py.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R, OUT = ROOT / 'results/season_paper', ROOT / 'results/talk_figs'
WEEKS = ['2024-04-15', '2024-07-08', '2024-10-14', '2025-01-13', '2025-06-23']
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 24, 'axes.labelsize': 26,
    'xtick.labelsize': 24, 'ytick.labelsize': 24, 'axes.titlesize': 26,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': '0.9', 'axes.axisbelow': True,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})
C_GNE, C_NO = '#e07b1a', '#8c959d'

Z = [np.load(R / f'gne_{w}/results.npz') for w in WEEKS]
rt_it = np.concatenate([z['rt_iters'].ravel() for z in Z])
rt_ok = np.concatenate([z['rt_conv'].ravel() for z in Z]).astype(bool)
da_it = np.concatenate([z['da_iters'].ravel() for z in Z])
da_ok = np.concatenate([z['da_conv'].ravel() for z in Z]).astype(bool)

BINS = [(1, 2, '1–2'), (3, 5, '3–5'), (6, 10, '6–10'), (11, 299, '11+')]


def shares(it, ok):
    s = [100 * np.mean(ok & (it >= lo) & (it <= hi)) for lo, hi, _ in BINS]
    s.append(100 * np.mean(~ok))
    assert abs(sum(s) - 100) < 1e-9
    return np.array(s)


fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), width_ratios=[1, 1])
names = [b[2] for b in BINS] + ['not\nconv.']
colors = [C_GNE] * len(BINS) + [C_NO]
for ax, it, ok, title in ((axes[0], rt_it, rt_ok, f'Real-time: {rt_it.size:,} steps'),
                          (axes[1], da_it, da_ok, f'Day-ahead: {da_it.size} days')):
    s = shares(it, ok)
    x = np.arange(len(s))
    ax.bar(x, s, 0.7, color=colors, edgecolor='white', lw=1.5)
    for xi, si in zip(x, s):
        lab = f'{si:.0f}%' if si >= 1 or si == 0 else f'{si:.1f}%'
        ax.text(xi, si + 2, lab, ha='center', va='bottom', fontsize=24, fontweight='bold',
                color='0.15')
    ax.set_xticks(x, names)
    ax.set_ylim(0, 112)
    ax.set_title(title, pad=14)
    ax.set_xlabel('ADMM iterations')
axes[0].set_ylabel('Share of solves [%]')
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(OUT / f's5_convergence.{ext}', dpi=200)

print(f'RT: {rt_it.size} solves, converged {100 * rt_ok.mean():.2f}%, median {np.median(rt_it):.0f} it, '
      f'95th pct {np.percentile(rt_it, 95):.0f} it, non-converged hit {np.unique(rt_it[~rt_ok])} it')
print(f'DA: {da_it.size} solves, converged {100 * da_ok.mean():.0f}%, median {np.median(da_it):.0f}, '
      f'max {da_it.max()} it')
print('RT shares', shares(rt_it, rt_ok).round(2), ' DA shares', shares(da_it, da_ok).round(2))
