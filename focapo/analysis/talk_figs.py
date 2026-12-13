"""
Figures for the FOCAPO talk's "beyond the paper" slides (no individual-baseline comparisons).
Reads results/analysis_tight/*.csv, writes results/talk_figs/{t1,t2,t3}_*.{png,pdf}.
  t1  GNE vs central planner, fleet profit, 81 weeks (tight ADMM, XGBoost forecaster)
  t2  forecast R², old (v1) vs new (v2 day-ahead) forecaster, 81 test weeks
  t3  stochastic vs deterministic GNE, 5 weeks
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
A, OUT = ROOT / 'results/analysis_tight', ROOT / 'results/talk_figs'
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GRAY, INK, MUTED = '#2F6DB5', '#D9822B', '#9AA0A6', '#1F2328', '#5F6670'
plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': GRAY, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.grid': True, 'grid.color': '#E6E8EB',
                     'grid.linewidth': 0.8, 'axes.axisbelow': True, 'legend.frameon': False})


def save(fig, name):
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=200)
    plt.close(fig)


# t1 ── GNE vs central over 81 weeks
w = pd.read_csv(A / 'weekly_fleet.csv', parse_dates=['week'])
gap = w.gap_central_pct
fig, (ax, bx) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, height_ratios=[2.2, 1])
ax.plot(w.week, w.central / 1e3, color=GRAY, lw=2, label='Central planner (one operator)')
ax.plot(w.week, w.gne / 1e3, 'o', ms=5, color=BLUE, mec='white', mew=0.8,
        label='GNE (six independent agents)')
ax.set_ylabel('Fleet profit\n($k / week)')
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 0.98), ncol=2)
ax.set_title(f'Over 81 weeks the GNE earns {w.gne.sum() / w.central.sum() * 100:.1f}% of the '
             f'central-planner profit (within ±1% in {(gap.abs() <= 1).sum()} of {len(w)} weeks)',
             loc='left', fontsize=13, color=INK, pad=34)
dg = w.gne - w.central
bx.bar(w.week, dg, width=5, color=np.where(dg >= 0, BLUE, ORANGE))
bx.axhline(0, color=GRAY, lw=1)
bx.set_ylabel('GNE − central\n($ / week)')
save(fig, 't1_gne_vs_central_81wk')

# t2 ── forecast R², old vs new
r = pd.read_csv(A / 'forecast_r2_combined.csv', index_col=0)
v2 = pd.read_csv(A / 'forecast_r2_v2.csv', index_col=0).r2_pooled_xgb
lab = {'da_da': 'DA price', 'solar_da': 'Solar\nday-ahead', 'wind_da': 'Wind\nday-ahead',
       'rt_k1': 'RT price\n5 min', 'rt_k12': 'RT price\n1 h', 'solar_rt': 'Solar\nreal-time',
       'wind_rt': 'Wind\nreal-time'}
x = np.arange(len(lab)); bw = 0.36
fig, ax = plt.subplots(figsize=(11, 4.8))
ax.bar(x - bw / 2 - 0.01, r.old.clip(lower=0), bw, color=GRAY, label='Price & generation history only')
ax.bar(x + bw / 2 + 0.01, r.combined.clip(lower=0), bw, color=BLUE,
       label='+ PJM demand forecast, weather forecasts (day-ahead)')
for i, k in enumerate(lab):
    ax.text(x[i] + bw / 2 + 0.01, max(r.combined[k], 0) + 0.02, f'{r.combined[k]:.2f}',
            ha='center', fontsize=11, color=INK)
    ax.text(x[i] - bw / 2 - 0.01, max(r.old[k], 0) + 0.02, f'{r.old[k]:.2f}',
            ha='center', fontsize=10, color=MUTED)
ax.set_xticks(x, list(lab.values())); ax.set_ylim(0, 1.08); ax.set_ylabel('Out-of-sample R²')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
ax.text(x[4], 0.10, 'no skill\n(R² ≈ 0)', ha='center', fontsize=10, color=MUTED)
ax.set_title('XGBoost forecasts, retrained weekly on past data only (81 test weeks)',
             loc='left', fontsize=13, color=INK)
save(fig, 't2_forecast_r2')

# t3 ── stochastic vs deterministic GNE
s = pd.read_csv(A / 'stoch_vs_det.csv', header=[0, 1], index_col=0)['net_profit']
s = s.dropna(); s.index = pd.to_datetime(s.index).strftime('%d %b %Y')
x = np.arange(len(s)); bw = 0.36
fig, ax = plt.subplots(figsize=(11, 4.8))
ax.bar(x - bw / 2 - 0.01, s.gne_det, bw, color=GRAY, label='GNE, deterministic (point forecast)')
ax.bar(x + bw / 2 + 0.01, s.gne_stoch, bw, color=BLUE, label='GNE, stochastic (forecast-error scenarios)')
for i, (d, st) in enumerate(zip(s.gne_det, s.gne_stoch)):
    ax.text(x[i] + bw / 2 + 0.01, st + 80, f'{st - d:+,.0f}', ha='center', fontsize=11, color=INK)
ax.set_xticks(x, s.index); ax.set_ylabel('Fleet net profit ($ / week)')
ax.legend(loc='upper right')
tot = s.gne_stoch.sum() - s.gne_det.sum()
ax.set_title(f'Stochastic planning adds ${tot:,.0f} over 5 weeks '
             f'(+{tot / s.gne_det.sum() * 100:.1f}%), better in '
             f'{(s.gne_stoch > s.gne_det).sum()} of {len(s)} weeks', loc='left', fontsize=13, color=INK)
save(fig, 't3_stochastic_vs_det')
print('wrote', sorted(p.name for p in OUT.glob('*.png')))
