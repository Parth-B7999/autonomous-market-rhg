"""
Look-ahead (data leak) test for every forecaster feature, v1 and v2.

For a forecast made at information time I, every input value that would not yet be
published at I is replaced by NaN, the features are rebuilt from the blanked data, and
compared with the features used in training/simulation.  Any difference = a feature
that looks into the future.

Publication times assumed (EPT, hour-beginning timestamps t):
  DA price of hour t           day(t)-1 13:30   (DAM results)
  RT price 5-min interval t    t + 5 min
  load, solar, wind, fuel mix  t + 1 h          (metered hour complete)
  PJM DA demand forecast t     day(t)-1 00:00   (ASSUMED before the 11:00 bid deadline)
  weather *_d2 / *_d1          t - 48 h / t - 24 h  (Open-Meteo previous_day2 / day1)
Information time I:
  DA forecast for day d        d-1 11:00
  RT price, anchor step a      end of step a  (= its timestamp + 5 min)
  RT renewables, anchor hour j end of hour j
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'forecaster'))
from data import load_hourly, load_rt5, load_exog, load_fuels               # noqa: E402
from features import (da_features_v2, rt_rows_v2, ren_rt_rows_v2,           # noqa: E402
                      K_RT, M_REN)

h, rt5, ex, fu = load_hourly(), load_rt5(), load_exog(), load_fuels()
D = pd.Timedelta
pub_h = pd.DataFrame(index=h.index)
pub_h['da'] = h.index.normalize() - D(days=1) + D(hours=13, minutes=30)
for c in ('rt', 'load', 'solar', 'wind'):
    pub_h[c] = h.index + D(hours=1)
pub_ex = pd.DataFrame(index=ex.index)
for c in ex.columns:
    pub_ex[c] = (ex.index.normalize() - D(days=1) if c == 'load_fcst'
                 else ex.index - D(hours=48 if c.endswith('_d2') else 24))
pub_fu = pd.DataFrame({c: fu.index + D(hours=1) for c in fu.columns}, index=fu.index)
pub_rt5 = rt5.index + D(minutes=5)


def blank(df, pub, I):
    return df.where(pub <= I) if isinstance(df, pd.DataFrame) else df.where(pub <= I)


def cmp(a, b):
    a, b = a.to_numpy(float), b.to_numpy(float)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    return ~same


weeks = ['2024-04-15', '2024-07-08', '2024-10-14', '2025-01-13', '2025-06-23', '2025-11-10']
rng = np.random.default_rng(0)
bad = {}

# day-ahead features
X0 = da_features_v2(h, ex, fu)
for w in weeks:
    for d in pd.date_range(w, periods=7, freq='D'):
        I = d - D(days=1) + D(hours=11)
        Xb = da_features_v2(blank(h, pub_h, I), blank(ex, pub_ex, I), blank(fu, pub_fu, I))
        rows = slice(d, d + D(hours=23))
        diff = cmp(X0.loc[rows], Xb.loc[rows])
        for j, c in enumerate(X0.columns):
            if diff[:, j].any():
                bad.setdefault(('DA', c), 0); bad[('DA', c)] += int(diff[:, j].sum())
n_da = len(weeks) * 7 * 24

# real-time price features (sampled anchors)
ks = np.arange(1, K_RT + 1)
n_rt = 0
for w in weeks:
    p0 = rt5.index.get_loc(pd.Timestamp(w))
    for a in rng.choice(np.arange(p0, p0 + 7 * 288), 40, replace=False):
        I = rt5.index[a] + D(minutes=5)
        X0r, _ = rt_rows_v2(rt5, h, ex, np.array([a]), ks)
        Xbr, _ = rt_rows_v2(rt5.where(pub_rt5 <= I), blank(h, pub_h, I), blank(ex, pub_ex, I),
                            np.array([a]), ks)
        diff = cmp(X0r, Xbr)
        n_rt += len(ks)
        for j, c in enumerate(X0r.columns):
            if diff[:, j].any():
                bad.setdefault(('RT', c), 0); bad[('RT', c)] += int(diff[:, j].sum())

# real-time renewables (sampled anchors)
ms = np.arange(1, M_REN + 1)
n_ren = 0
for c in ('solar', 'wind'):
    s = h[c]
    for w in weeks:
        q0 = s.index.get_loc(pd.Timestamp(w))
        for j0 in rng.choice(np.arange(q0, q0 + 7 * 24), 30, replace=False):
            I = s.index[j0] + D(hours=1)
            X0s, _ = ren_rt_rows_v2(s, ex, np.array([j0]), ms)
            Xbs, _ = ren_rt_rows_v2(s.where(pub_h[c] <= I), blank(ex, pub_ex, I), np.array([j0]), ms)
            diff = cmp(X0s, Xbs)
            n_ren += len(ms)
            for j, col in enumerate(X0s.columns):
                if diff[:, j].any():
                    bad.setdefault((f'REN_{c}', col), 0); bad[(f'REN_{c}', col)] += int(diff[:, j].sum())

print(f'checked: {n_da} DA rows x {X0.shape[1]} features, {n_rt} RT-price rows, '
      f'{n_ren} RT-renewable rows, weeks {weeks}')
if bad:
    print('FEATURES THAT USE NOT-YET-PUBLISHED DATA (stage, feature): rows affected')
    for k, v in sorted(bad.items()):
        print('  ', k, v)
else:
    print('no feature uses data published after its information time')
