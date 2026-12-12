"""
get_external_data.py — download the public, key-free data used as extra forecaster inputs.

    python focapo/tools/get_external_data.py            # from the repo root
    python focapo/tools/get_external_data.py weather    # weather only

1. EIA-930 (eia.gov grid monitor, six-month balance files), PJM rows only:
   PJM's day-ahead demand forecast, demand, interchange, generation by fuel.
   -> data/raw/eia930_pjm_2024_2025.csv
2. Open-Meteo "previous runs" archive: weather forecasts as issued one day
   (_d1, lead >= 24 h: real-time models) and two days (_d2, lead >= 48 h: made
   before the 11:00 day-ahead bid deadline for every hour of the next day)
   earlier, hourly, at 16 PJM sites
   (wind farms, solar farms, large load centres), 2024-02-16 .. 2025-12-31.
   -> data/raw/openmeteo_prevday1_2024_2025.csv
PJM Data Miner itself refuses requests from outside the US (HTTP 403), hence these.
"""
from __future__ import annotations

import csv
import io
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[2] / 'data' / 'raw'
EIA = 'https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_{}.csv'
HALVES = ('2024_Jan_Jun', '2024_Jul_Dec', '2025_Jan_Jun', '2025_Jul_Dec')
EIA_COLS = {
    'Local Time at End of Hour': 'local_end', 'UTC Time at End of Hour': 'utc_end',
    'Demand Forecast (MW)': 'demand_fcst_da', 'Demand (MW)': 'demand', 'Net Generation (MW)': 'net_gen',
    'Total Interchange (MW)': 'interchange', 'Net Generation (MW) from Coal': 'gen_coal',
    'Net Generation (MW) from Natural Gas': 'gen_gas', 'Net Generation (MW) from Nuclear': 'gen_nuclear',
    'Net Generation (MW) from All Petroleum Products': 'gen_oil',
    'Net Generation (MW) from Hydropower and Pumped Storage': 'gen_hydro',
    'Net Generation (MW) from Solar': 'gen_solar', 'Net Generation (MW) from Wind': 'gen_wind',
    'Net Generation (MW) from Other Fuel Sources': 'gen_other',
}
SITES = {  # name: (lat, lon, role)
    'IL_McLean_wind': (40.45, -88.85, 'wind'), 'IN_Benton_wind': (40.60, -87.30, 'wind'),
    'OH_VanWert_wind': (40.85, -84.60, 'wind'), 'PA_Somerset_wind': (39.95, -79.05, 'wind'),
    'WV_MtStorm_wind': (39.20, -79.25, 'wind'),
    'VA_Spotsylvania_solar': (38.20, -77.60, 'solar'), 'NJ_Burlington_solar': (40.00, -74.70, 'solar'),
    'MD_Kent_solar': (39.25, -76.00, 'solar'), 'OH_Hardin_solar': (40.65, -83.65, 'solar'),
    'IN_Jasper_solar': (41.00, -87.10, 'solar'),
    'Philadelphia': (39.95, -75.16, 'load'), 'WashingtonDC': (38.90, -77.04, 'load'),
    'Chicago': (41.88, -87.63, 'load'), 'Columbus': (39.96, -83.00, 'load'),
    'Pittsburgh': (40.44, -80.00, 'load'), 'Richmond': (37.54, -77.44, 'load'),
}
OM_VARS = ('wind_speed_100m', 'shortwave_radiation', 'temperature_2m', 'cloud_cover')


def _get(url: str, timeout: int = 600) -> bytes:
    for a in range(5):
        try:
            return urllib.request.urlopen(url, timeout=timeout).read()
        except Exception as e:                                     # noqa: BLE001
            print(f'  retry {a + 1}: {str(e)[:60]}')
            time.sleep(10 * (a + 1))
    raise RuntimeError(f'failed: {url}')


def eia930() -> Path:
    frames = []
    for half in HALVES:
        print('EIA-930', half)
        d = pd.read_csv(io.BytesIO(_get(EIA.format(half))), low_memory=False)
        frames.append(d[d['Balancing Authority'] == 'PJM'])
    d = pd.concat(frames)[list(EIA_COLS)].rename(columns=EIA_COLS)
    for c in list(EIA_COLS.values())[2:]:
        d[c] = pd.to_numeric(d[c].astype(str).str.replace(',', ''), errors='coerce')
    d['utc_end'] = pd.to_datetime(d['utc_end'], format='%m/%d/%Y %I:%M:%S %p')
    d = d.sort_values('utc_end').drop_duplicates('utc_end')
    out = RAW / 'eia930_pjm_2024_2025.csv'
    d.to_csv(out, index=False)
    return out


def openmeteo() -> Path:
    var = ','.join(f'{v}_previous_day{k}' for k in (1, 2) for v in OM_VARS)
    rows = []
    for name, (la, lo, role) in SITES.items():
        print('Open-Meteo', name)
        url = (f'https://previous-runs-api.open-meteo.com/v1/forecast?latitude={la}&longitude={lo}'
               f'&start_date=2024-02-16&end_date=2025-12-31&hourly={var}&timezone=America/New_York')
        h = json.loads(_get(url, 180))['hourly']
        rows += [[name, role, t] + [h[f'{v}_previous_day{k}'][i] for k in (1, 2) for v in OM_VARS]
                 for i, t in enumerate(h['time'])]
        time.sleep(2)
    out = RAW / 'openmeteo_prevday1_2024_2025.csv'
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['site', 'role', 'time_ept', *(f'{v}_d{k}' for k in (1, 2) for v in OM_VARS)])
        w.writerows(rows)
    return out


if __name__ == '__main__':
    RAW.mkdir(parents=True, exist_ok=True)
    import sys
    if 'weather' not in sys.argv[1:]:
        print('wrote', eia930())
    print('wrote', openmeteo())
