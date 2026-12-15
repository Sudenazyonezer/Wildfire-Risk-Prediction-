import argparse
import os
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / 'data' / 'archive'
GRID = ARCHIVE / 'cells.csv'
URL = 'https://archive-api.open-meteo.com/v1/archive'
VARIABLE = 'soil_temperature_0_to_7cm'
COLUMNS = ['cell_id', 'date', 'soil_temperature', 'elevation']


def fetch(session, lat, lon, year):
    params = dict(latitude=lat, longitude=lon, start_date=f'{year}-01-01',
                  end_date=f'{year}-12-31', hourly=VARIABLE,
                  timezone='Europe/Istanbul')
    for attempt in range(4):
        try:
            r = session.get(URL, params=params, timeout=120)
            if r.status_code == 429:
                if 'daily' in r.text.lower():
                    raise SystemExit('Daily API limit reached. Run again later to resume.')
                print('Rate limit: waiting 65 seconds', flush=True)
                time.sleep(65)
                continue
            r.raise_for_status()
            data = r.json()
            hourly = pd.DataFrame(data['hourly'])
            hourly['date'] = pd.to_datetime(hourly['time']).dt.strftime('%Y-%m-%d')
            daily = hourly.groupby('date')[VARIABLE].mean().rename('soil_temperature').reset_index()
            expected = set(pd.date_range(params['start_date'], params['end_date']).strftime('%Y-%m-%d'))
            if set(daily['date']) != expected:
                raise ValueError('Incomplete date range')
            daily['elevation'] = data.get('elevation')
            return daily.round(4)
        except (requests.RequestException, ValueError, KeyError) as exc:
            print(f'Attempt {attempt+1}/4: {exc}', flush=True)
            time.sleep(5 * (attempt+1))
    raise RuntimeError('API request failed after retries')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--year', type=int, choices=range(2019, 2023))
    parser.add_argument('--test', type=int, help='Only first N grid cells')
    args = parser.parse_args()
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    grid = pd.read_csv(GRID, dtype={'cell_id': str})
    if grid['cell_id'].duplicated().any() or grid[['cell_id','lat','lon']].isna().any().any():
        raise ValueError('Invalid or duplicate grid cells')
    if args.test is not None:
        if args.test < 1:
            parser.error('--test must be positive')
        grid = grid.head(args.test)
    failures = []
    with requests.Session() as session:
        for year in ([args.year] if args.year else range(2019, 2023)):
            out = ARCHIVE / f'soil_{year}.csv'
            expected = set(pd.date_range(f'{year}-01-01', f'{year}-12-31').strftime('%Y-%m-%d'))
            old = pd.read_csv(out, dtype={'cell_id':str, 'date':str}) if out.exists() else pd.DataFrame(columns=COLUMNS)
            if list(old.columns) != COLUMNS:
                raise ValueError(f'Unexpected columns in {out}')
            done = {pid for pid, group in old.groupby('cell_id') if set(group.date) == expected and not group.date.duplicated().any()}
            # Remove partial cells before retrying; atomic rewrite protects existing data.
            if len(old) and not old.cell_id.isin(done).all():
                tmp = out.with_suffix('.tmp')
                old[old.cell_id.isin(done)].to_csv(tmp, index=False)
                os.replace(tmp, out)
            for i, row in enumerate(grid.itertuples(index=False), 1):
                if row.cell_id in done:
                    continue
                try:
                    daily = fetch(session, row.lat, row.lon, year)
                    daily.insert(0, 'cell_id', row.cell_id)
                    daily[COLUMNS].to_csv(out, mode='a', header=not out.exists() or out.stat().st_size == 0, index=False)
                    print(f'{year} [{i}/{len(grid)}] {row.cell_id}: {len(daily)} days', flush=True)
                except RuntimeError as exc:
                    failures.append((year, row.cell_id))
                    print(f'FAILED {year} {row.cell_id}: {exc}', flush=True)
                time.sleep(1)
            if out.exists():
                df = pd.read_csv(out)
                print(f'{out.name}: {len(df)} rows; duplicates={df.duplicated(["cell_id","date"]).sum()}; missing values={df.isna().sum().to_dict()}')
    if failures:
        print('Failed cells (rerun to retry):', failures)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
