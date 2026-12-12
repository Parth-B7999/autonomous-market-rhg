"""
forecast_r2.py — out-of-sample R² of the per-week XGBoost forecasters.

For each test week W the saved models (trained only on data before W) forecast
the 7 days of W; R² = 1 − SSE/SST against the realised PJM data.  Reports R²
pooled over all weeks and the per-week median, next to the naive rules
(DA: same hour yesterday; RT: last price persists; renewables RT: last value).

    python analysis/forecast_r2.py [--out results/analysis_tight]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'forecaster'))
from data import load_hourly, load_rt5                      # noqa: E402
from features import da_features, rt_rows, ren_rt_rows, K_RT, M_REN   # noqa: E402
from train import Model, MODEL_DIR, _pos                     # noqa: E402


def r2(y, f) -> float:
    y, f = np.asarray(y, float), np.asarray(f, float)
    ok = np.isfinite(y) & np.isfinite(f)
    y, f = y[ok], f[ok]
    sst = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - f) ** 2).sum() / sst) if sst > 0 else np.nan


def week_pairs(week: str, h: pd.DataFrame, rt5: pd.Series, n_days: int = 7) -> dict:
    """(actual, xgb forecast, naive forecast) for every target on the test week."""
    W = pd.Timestamp(week); E = W + pd.Timedelta(days=n_days)
    M = {k: Model.load(MODEL_DIR / week / f'{k}.json')
         for k in ('da', 'solar', 'wind', 'rt', 'solar_rt', 'wind_rt')}
    out = {}
    X = da_features(h).loc[W:E - pd.Timedelta(hours=1)]
    for c in ('da', 'solar', 'wind'):
        f = M[c].predict(X)
        f = f if c == 'da' else np.maximum(f, 0.0)
        out[f'{c}_da'] = (h[c].reindex(X.index).to_numpy(), f, X['da_l24'].to_numpy() if c == 'da' else None)
    a = np.arange(_pos(rt5.index, W) - 1, _pos(rt5.index, E) - K_RT - 1)
    Xr, T = rt_rows(rt5, h['da'], a, np.arange(1, K_RT + 1))
    y = rt5.to_numpy()[T].reshape(len(a), K_RT)
    f = M['rt'].predict(Xr).reshape(len(a), K_RT)
    last = rt5.to_numpy()[a]
    for k in (1, 12):
        out[f'rt_k{k}'] = (y[:, k - 1], f[:, k - 1], last)
    for c in ('solar', 'wind'):
        s = h[c]
        b = np.arange(_pos(s.index, W) - 1, _pos(s.index, E) - M_REN - 1)
        Xs, Ts = ren_rt_rows(s, b, np.arange(1, M_REN + 1))
        ys = s.to_numpy()[Ts].reshape(len(b), M_REN)[:, 0]
        fs = np.maximum(M[f'{c}_rt'].predict(Xs), 0.0).reshape(len(b), M_REN)[:, 0]
        out[f'{c}_rt'] = (ys, fs, s.to_numpy()[b])
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'results' / 'analysis_tight'))
    a = ap.parse_args(argv)
    weeks = [l.strip() for l in open(ROOT / 'chtc' / 'params' / 'weeks_ok.txt') if l.strip()]
    h, rt5 = load_hourly(), load_rt5()
    per_week, pool = [], {}
    for w in weeks:
        P = week_pairs(w, h, rt5)
        row = {'week': w}
        for k, (y, f, n) in P.items():
            row[f'{k}_xgb'] = r2(y, f)
            if n is not None:
                row[f'{k}_naive'] = r2(y, n)
            pool.setdefault(k, []).append((y, f, n))
        per_week.append(row)
    PW = pd.DataFrame(per_week).set_index('week')
    rows = []
    for k, L in pool.items():
        y = np.concatenate([t[0] for t in L]); f = np.concatenate([t[1] for t in L])
        n = None if L[0][2] is None else np.concatenate([t[2] for t in L])
        rows.append(dict(target=k, r2_pooled_xgb=r2(y, f), r2_pooled_naive=r2(y, n) if n is not None else np.nan,
                         r2_week_median_xgb=PW[f'{k}_xgb'].median(),
                         r2_week_median_naive=PW[f'{k}_naive'].median() if f'{k}_naive' in PW else np.nan))
    S = pd.DataFrame(rows).set_index('target')
    PW.to_csv(Path(a.out) / 'forecast_r2_weekly.csv')
    S.to_csv(Path(a.out) / 'forecast_r2.csv')
    print(f'{len(weeks)} weeks'); print(S.round(3).to_string())


if __name__ == '__main__':
    main()
