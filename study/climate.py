"""Cache ERA5 humidity two days before the race and race-day precipitation for evaluation."""
from datetime import date, timedelta
from pathlib import Path
import time
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parent / "cache" / "race_climate"
CACHE.mkdir(exist_ok=True, parents=True)
session = requests.Session()
rows = []
for source in ["results", "season2026"]:
    races = pd.read_parquet(ROOT / (source+".parquet")).drop_duplicates(["year","round"])
    for race in races.sort_values(["year","round"]).itertuples():
        day = str(date.fromisoformat(race.date) - timedelta(days=2))
        path = CACHE / f"{race.year}-{race.round}.json"
        for attempt in range(6):
            if path.exists():
                break
            try:
                time.sleep(.6)
                response = session.get("https://archive-api.open-meteo.com/v1/archive", params=dict(
                    latitude=race.lat, longitude=race.lng, start_date=day, end_date=race.date,
                    hourly="relative_humidity_2m,precipitation",models="era5"), timeout=25)
                response.raise_for_status()
                assert len(response.json()["hourly"]["time"]) == 72
                path.write_bytes(response.content)
            except Exception as exc:
                print(exc,flush=True)
                if attempt==5:
                    raise
                time.sleep(6*(attempt+1))
        import json
        h = pd.DataFrame(json.loads(path.read_bytes())["hourly"])
        assert h.time.iloc[0][:10] == day and h.time.iloc[-1][:10] == race.date
        rows.append([race.year,race.round,day,h.relative_humidity_2m.iloc[:24].mean(),
                     h.precipitation.iloc[-24:].sum(min_count=24)])
        if len(rows)%25==0:
            print(len(rows),flush=True)
df = pd.DataFrame(rows,columns=["year","round","weather_day","humidity","race_day_mm"])
assert df.notna().all().all() and len(df)==275
df.to_csv(ROOT/"climate.csv",index=False)

