"""
fetch_firms.py
Fetches VIIRS active-fire detections from the NASA FIRMS area API for a bounding
box around Türkiye, 2023-01-01 .. 2025-12-31, in small date chunks, and appends
everything to ONE raw file (firms_raw_2023_2025.csv). Resumable: finished chunks
are recorded in firms_progress.txt and skipped on the next run.

Setup & Usage:
    1. Install dependencies:
        pip install -r requirements.txt
    2. Add your API key to the .env file in the project root:
        FIRMS_MAP_KEY=your_key_here
    3. Run the script:
        python src/fetch_firms.py --availability   # check source date coverage
        python src/fetch_firms.py --test 3         # fetch only the first 3 chunks
        python src/fetch_firms.py                  # fetch all chunks (resumable)
        python src/fetch_firms.py --check          # verify chunks & build final CSV

The raw file still contains the whole bounding box (it also covers parts of
neighbouring countries and sea). Filtering to Turkish grid cells, removing
low-confidence detections and fixed industrial sources is a separate next step.
"""

import argparse
import datetime as dt
import io
import os
import time
from pathlib import Path
import pandas as pd
import requests
from dotenv import load_dotenv

BASE = "https://firms.modaps.eosdis.nasa.gov/api"
START = dt.date(2019, 1, 1)
SP, NRT = "VIIRS_NOAA20_SP", "VIIRS_NOAA20_NRT"
BBOX = "25.5,35.5,45.0,42.5"
ROOT = Path("firms_2019_2026")
OUT_DIR = Path("data/processed")
load_dotenv()
KEY = os.environ.get("FIRMS_MAP_KEY", "").strip()
SESSION = requests.Session()

def get_csv(path, required):
    if not KEY:
        raise SystemExit("Set FIRMS_MAP_KEY first.")
    for attempt in range(4):
        try:
            r = SESSION.get(f"{BASE}/{path}", timeout=120)
            if r.status_code == 200:
                df = pd.read_csv(io.StringIO(r.text))
                if set(required).issubset(df.columns):
                    return df
            if "invalid" in r.text.lower() and "key" in r.text.lower():
                raise SystemExit("Invalid FIRMS_MAP_KEY.")
            wait = 600 if r.status_code == 429 or "transaction" in r.text.lower() else 5*(attempt+1)
        except (requests.RequestException, ValueError):
            wait = 5*(attempt+1)
        print(f"Request failed; retry in {wait}s")
        time.sleep(wait)
    raise RuntimeError("No valid CSV response after four attempts.")

def availability():
    df = get_csv(f"data_availability/csv/{KEY}/ALL", ["data_id","min_date","max_date"])
    print(df.to_string(index=False))
    return {r.data_id: (dt.date.fromisoformat(r.min_date), dt.date.fromisoformat(r.max_date))
            for r in df.itertuples() if r.data_id in (SP,NRT)}

def plan(cov, end):
    day = START
    while day <= end:
        source = next((s for s in (SP,NRT) if s in cov and cov[s][0] <= day <= cov[s][1]), None)
        if source is None:
            raise SystemExit(f"No NOAA-20 coverage for {day}; do not label it negative.")
        last = min(end, cov[source][1], day+dt.timedelta(days=4))
        if source == NRT and SP in cov and day < cov[SP][0]:
            last = min(last, cov[SP][0]-dt.timedelta(days=1))
        yield source, day, last
        day = last + dt.timedelta(days=1)

def atomic_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--availability", action="store_true")
    ap.add_argument("--test", type=int)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--end", type=dt.date.fromisoformat, default=min(dt.date(2026,12,31),dt.datetime.now(dt.timezone.utc).date()-dt.timedelta(days=1)))
    ap.add_argument("--sp-only", action="store_true")
    a = ap.parse_args()
    cov = availability()
    if a.availability: return
    if a.sp_only: cov = {s:v for s,v in cov.items() if s==SP}
    if not cov: raise SystemExit("No source available.")
    end = min(a.end, max(v[1] for v in cov.values()))
    if end < START: raise SystemExit("Invalid end date.")
    chunks = list(plan(cov,end))
    ROOT.mkdir(exist_ok=True)
    paths = [ROOT/f"{s}_{d}_{e}.csv" for s,d,e in chunks]
    print(f"Period: {START} to {end}; {len(chunks)} chunks")
    if not a.check:
        for i, ((s,d,e),path) in enumerate(zip(chunks,paths),1):
            if a.test is not None and i>a.test: break
            if path.exists(): continue
            df = get_csv(f"area/csv/{KEY}/{s}/{BBOX}/{(e-d).days+1}/{d}", ["latitude","longitude","acq_date","confidence"])
            dates = pd.to_datetime(df.acq_date, errors="raise").dt.date
            if not dates.between(d,e).all(): raise RuntimeError("Unexpected acquisition dates.")
            df["source"] = s
            atomic_csv(df,path)
            print(f"{i}/{len(chunks)} {d}..{e} {s}: {len(df)} detections")
            time.sleep(2)
    missing = [str(x) for x in paths if not x.exists()]
    print(f"Complete chunks: {len(paths)-len(missing)}/{len(paths)}")
    if missing:
        print("Incomplete; no final CSV produced for this run.")
        return
    df = pd.concat([pd.read_csv(x) for x in paths],ignore_index=True).drop_duplicates()
    target = OUT_DIR / f"firms_raw_2019_{end.isoformat()}.csv"
    atomic_csv(df,target)
    print(df.groupby([df.acq_date.astype(str).str[:4],"source"]).size())
    print(f"Saved {target}; {len(df)} rows")

if __name__ == "__main__":
    main()