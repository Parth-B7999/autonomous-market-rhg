"""Features that only use information available when the forecast is made.

Day-ahead stage (issued on day d-1 for every hour of day d):
    calendar of the target hour; DA price 24 h and 168 h earlier (published
    the day before); mean DA price of day d-1; RT price, load, solar, wind
    48 h and 168 h earlier (day d-2 is fully metered).  No same-day actuals.

Real-time stage (5-min price, anchor a = last realised step, target a+k):
    last 3 realised 5-min prices, mean of the last hour, the DA price of the
    target hour (known), calendar of the target, horizon k = 1..K_RT.

Real-time renewables (hourly, anchor j = last metered hour, target j+m):
    value at j and j-1, value 24 h before the target, calendar, horizon m.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

K_RT = 26          # 5-min steps ahead (covers RTM horizon 12 and 65-min commitment)
M_REN = 4          # hours ahead for RT renewables

DA_FEATURES = ['hour', 'dow', 'month', 'weekend',
               'da_l24', 'da_l168', 'da_prevday_mean', 'rt_l48', 'rt_l168',
               'load_l48', 'load_l168', 'solar_l48', 'solar_l168', 'wind_l48', 'wind_l168']
RT_FEATURES = ['p1', 'p2', 'p3', 'p_mean12', 'da_target', 'hour', 'minute', 'dow', 'month', 'k']
REN_RT_FEATURES = ['v0', 'v1', 'v_l24', 'hour', 'month', 'm']


def da_features(h: pd.DataFrame) -> pd.DataFrame:
    """One row per hourly timestamp of h (target hour)."""
    X = pd.DataFrame(index=h.index)
    X['hour'] = h.index.hour
    X['dow'] = h.index.dayofweek
    X['month'] = h.index.month
    X['weekend'] = (h.index.dayofweek >= 5).astype(int)
    X['da_l24'] = h['da'].shift(24)
    X['da_l168'] = h['da'].shift(168)
    day_mean = h['da'].resample('D').mean()
    X['da_prevday_mean'] = (day_mean.shift(1)
                            .reindex(h.index.normalize()).to_numpy())
    for c in ('rt', 'load', 'solar', 'wind'):
        X[f'{c}_l48'] = h[c].shift(48)
        X[f'{c}_l168'] = h[c].shift(168)
    return X[DA_FEATURES]


def rt_rows(rt5: pd.Series, da_hourly: pd.Series, anchors: np.ndarray,
            ks: np.ndarray) -> pd.DataFrame:
    """Rows for (anchor index, horizon k) pairs; indices are positions in rt5."""
    v = rt5.to_numpy()
    idx = rt5.index
    A = np.repeat(anchors, len(ks))
    K = np.tile(ks, len(anchors))
    T = A + K
    csum = np.concatenate([[0.0], np.cumsum(v)])
    mean12 = (csum[A + 1] - csum[np.maximum(A - 11, 0)]) / np.minimum(A + 1, 12)
    t_ts = idx[np.minimum(T, len(idx) - 1)]
    da_t = da_hourly.reindex(t_ts.floor('h')).to_numpy()
    X = pd.DataFrame({
        'p1': v[A], 'p2': v[A - 1], 'p3': v[A - 2], 'p_mean12': mean12,
        'da_target': da_t, 'hour': t_ts.hour, 'minute': t_ts.minute,
        'dow': t_ts.dayofweek, 'month': t_ts.month, 'k': K,
    })
    return X[RT_FEATURES], T


def ren_rt_rows(s: pd.Series, anchors: np.ndarray, ms: np.ndarray):
    v = s.to_numpy()
    idx = s.index
    A = np.repeat(anchors, len(ms))
    M = np.tile(ms, len(anchors))
    T = A + M
    t_ts = idx[np.minimum(T, len(idx) - 1)]
    X = pd.DataFrame({'v0': v[A], 'v1': v[A - 1], 'v_l24': v[np.maximum(T - 24, 0)],
                      'hour': t_ts.hour, 'month': t_ts.month, 'm': M})
    return X[REN_RT_FEATURES], T


# ── v2: adds forecasts known at bid time (see data.load_exog) ──────────────────
# Day-ahead: PJM day-ahead demand forecast and weather issued >= 48 h before the
# hour (before the 11:00 bid deadline of day d-1); fuel mix 48 h earlier.
# Real-time: weather issued >= 24 h before the hour; last metered hour of
# wind/solar/load (same information assumption as the RT renewable model).
DA_FEATURES_V2 = DA_FEATURES + [
    'da_l48', 'da_l72', 'da_prevday_max', 'da_prevday_min',
    'load_fcst', 'load_fcst_dmax', 'load_fcst_vs_l168',
    'ws_d2', 'ws3_d2', 'sw_d2', 'cloud_d2', 'temp_d2', 'temp_dmax_d2', 'cdd', 'hdd',
    'gas_l48', 'coal_l48', 'nuclear_l48', 'gen_l48']
RT_FEATURES_V2 = RT_FEATURES + [
    'p6', 'p12', 'p24', 'p_std12', 'spread', 'da_next',
    'load_fcst_t', 'ws_t', 'ws3_t', 'sw_t', 'temp_t', 'wind_last', 'solar_last', 'load_last']
REN_RT_FEATURES_V2 = REN_RT_FEATURES + ['ws_t', 'ws3_t', 'sw_t', 'cloud_t']


def da_features_v2(h: pd.DataFrame, ex: pd.DataFrame, fu: pd.DataFrame) -> pd.DataFrame:
    X = da_features(h).copy()
    X['da_l48'] = h['da'].shift(48)
    X['da_l72'] = h['da'].shift(72)
    day = h['da'].resample('D')
    dn = h.index.normalize()
    X['da_prevday_max'] = day.max().shift(1).reindex(dn).to_numpy()
    X['da_prevday_min'] = day.min().shift(1).reindex(dn).to_numpy()
    e = ex.reindex(h.index)
    X['load_fcst'] = e['load_fcst']
    X['load_fcst_dmax'] = e['load_fcst'].groupby(dn).transform('max').to_numpy()
    X['load_fcst_vs_l168'] = e['load_fcst'] - h['load'].shift(168)
    for c in ('ws', 'ws3', 'sw', 'cloud', 'temp'):
        X[f'{c}_d2'] = e[f'{c}_d2']
    X['temp_dmax_d2'] = e['temp_d2'].groupby(dn).transform('max').to_numpy()
    X['cdd'] = (e['temp_d2'] - 18.0).clip(lower=0.0)
    X['hdd'] = (18.0 - e['temp_d2']).clip(lower=0.0)
    f = fu.reindex(h.index)
    for c, n in (('gas', 'gas_l48'), ('coal', 'coal_l48'), ('nuclear', 'nuclear_l48'), ('gen_total', 'gen_l48')):
        X[n] = f[c].shift(48)
    return X[DA_FEATURES_V2]


def _at(series: pd.Series, ts: pd.DatetimeIndex) -> np.ndarray:
    return series.reindex(ts).to_numpy(dtype=float)


def rt_rows_v2(rt5: pd.Series, h: pd.DataFrame, ex: pd.DataFrame,
               anchors: np.ndarray, ks: np.ndarray):
    X, T = rt_rows(rt5, h['da'], anchors, ks)
    X = X.copy()
    v = rt5.to_numpy()
    idx = rt5.index
    A = np.repeat(anchors, len(ks))
    for lag in (6, 12, 24):
        X[f'p{lag}'] = v[np.maximum(A - lag + 1, 0)]
    win = np.lib.stride_tricks.sliding_window_view(np.concatenate([np.full(11, v[0]), v]), 12)
    X['p_std12'] = win[A].std(axis=1)
    a_ts = idx[A].floor('h')
    t_ts = idx[np.minimum(T, len(idx) - 1)].floor('h')
    X['spread'] = X['p1'].to_numpy() - _at(h['da'], a_ts)
    X['da_next'] = _at(h['da'], t_ts + pd.Timedelta(hours=1))
    X['load_fcst_t'] = _at(ex['load_fcst'], t_ts)
    for c in ('ws', 'ws3', 'sw', 'temp'):
        X[f'{c}_t'] = _at(ex[f'{c}_d1'], t_ts)
    last = a_ts - pd.Timedelta(hours=1)
    for c in ('wind', 'solar', 'load'):
        X[f'{c}_last'] = _at(h[c], last)
    return X[RT_FEATURES_V2], T


def ren_rt_rows_v2(s: pd.Series, ex: pd.DataFrame, anchors: np.ndarray, ms: np.ndarray):
    X, T = ren_rt_rows(s, anchors, ms)
    X = X.copy()
    t_ts = s.index[np.minimum(T, len(s.index) - 1)]
    for c in ('ws', 'ws3', 'sw', 'cloud'):
        X[f'{c}_t'] = _at(ex[f'{c}_d1'], t_ts)
    return X[REN_RT_FEATURES_V2], T
