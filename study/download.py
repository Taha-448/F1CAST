"""Refresh the historical input cache. Run from repository root."""
from pathlib import Path
from datetime import date, timedelta
import json
import time
import zipfile
import pandas as pd
import requests

CACHE = Path(__file__).resolve().parents[1] / "cache"
ARCHIVE = CACHE / "ergast.zip"
URL = "https://www.kaggle.com/api/v1/datasets/download/rohanrao/formula-1-world-championship-1950-2020"


def csv(name):
    with zipfile.ZipFile(ARCHIVE) as z:
        return pd.read_csv(z.open(name + ".csv"), na_values=["\\N"])


def get(name, url, params):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / (name + ".json")
    if not path.exists():
        for attempt in range(5):
            try:
                time.sleep(4.2 if 'jolpi' in url else .45)
                response = requests.get(url, params=params, timeout=30)
                response.raise_for_status()
                data = response.json()
                path.write_text(json.dumps(data))
                break
            except (requests.RequestException, ValueError) as exc:
                print(name, exc, flush=True)
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
    return json.loads(path.read_text())


def api(endpoint, year=2025):
    offset = 0
    while True:
        prefix = "" if year == 2025 else f"{year}-"
        page = get(prefix + endpoint.replace('/', '-') + str(offset),
                   f"https://api.jolpi.ca/ergast/f1/{year}/{endpoint}.json",
                   dict(limit=100, offset=offset))["MRData"]
        yield from (page["StandingsTable"]["StandingsLists"] if "StandingsTable" in page else page["RaceTable"]["Races"])
        offset += int(page["limit"])
        if offset >= int(page["total"]):
            break


def calendar():
    races = csv("races").query("2014 <= year <= 2024").merge(csv("circuits"), on="circuitId")
    rows = races[["year", "round", "date", "lat", "lng", "location"]].values.tolist()
    for r in api("results"):
        loc = r["Circuit"]["Location"]
        rows.append([2025, int(r["round"]), r["date"], float(loc["lat"]), float(loc["long"]), loc["locality"]])
    return pd.DataFrame(rows, columns=["year", "round", "date", "lat", "lng", "location"]).drop_duplicates()


def weather():
    rows = []
    for r in calendar().itertuples():
        day = str(date.fromisoformat(r.date) - timedelta(days=2))
        data = get(f"weather-{r.year}-{r.round}", "https://archive-api.open-meteo.com/v1/archive",
                   dict(latitude=r.lat, longitude=r.lng, start_date=day, end_date=day,
                        daily="temperature_2m_mean,precipitation_sum,wind_speed_10m_max", models="era5"))["daily"]
        assert data["time"] == [day]
        rows.append([r.year, r.round, day, data["temperature_2m_mean"][0],
                     data["precipitation_sum"][0], data["wind_speed_10m_max"][0]])
        if len(rows) % 20 == 0:
            print(len(rows), flush=True)
    pd.DataFrame(rows, columns=["year", "round", "weather_day", "temp", "precip", "wind"]).to_csv(
        "study/weather.csv", index=False)


if __name__ == "__main__":
    import sys
    CACHE.mkdir(exist_ok=True)
    if not ARCHIVE.exists():
        response = requests.get(URL, timeout=120)
        response.raise_for_status()
        ARCHIVE.write_bytes(response.content)
    if "sport" in sys.argv:
        list(api("results"))
        list(api("qualifying"))
        for n in range(1, 25):
            list(api(f"{n}/pitstops"))
            list(api(f"{n}/driverstandings"))
            print(n, flush=True)
    else:
        weather()
