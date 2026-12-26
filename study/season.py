"""Update the additional race selector data without changing the frozen benchmark."""
from datetime import date, timedelta
import pandas as pd
from download import api, get, csv
from build import recent, RACE


def race_index():
    old = csv("races").query("2014 <= year <= 2024")[RACE + ["name", "date"]]
    rows = [[year, int(r["round"]), r["raceName"], r["date"]]
            for year in (2025, 2026) for r in api("races", year)]
    races = pd.concat([old, pd.DataFrame(rows, columns=old.columns)]).sort_values(RACE)
    assert not races.duplicated(RACE).any()
    assert races.date.is_monotonic_increasing
    races.to_csv("study/races.csv", index=False)


def refresh():
    race_index()
    calendar = list(api("races", 2026))
    rounds = [int(r["round"]) for r in calendar]
    assert rounds == list(range(1, len(calendar)+1))
    rows = []
    for r in calendar:
        loc = r["Circuit"]["Location"]
        day = str(date.fromisoformat(r["date"]) - timedelta(days=2))
        rows.append([2026, int(r["round"]), r["raceName"], r["date"], float(loc["lat"]),
                     float(loc["long"]), loc["locality"], day])
    meta = pd.DataFrame(rows, columns=RACE + ["gp","date","lat","lng","location","weather_day"])
    data = recent(2026, rounds).merge(meta, on=RACE, validate="m:1")
    assert sorted(data["round"].unique()) == rounds
    assert not data.duplicated(RACE + ["driver"]).any()
    data = data.merge(weather(meta), on="round", validate="m:1")
    assert data[["temp", "precip", "wind"]].notna().all().all()
    assert data.groupby("round").finish.min().eq(1).all()
    data.sort_values(RACE + ["driver"]).to_parquet("study/season2026.parquet", index=False)


def weather(meta):
    observations = []
    for r in meta.itertuples():
        fields = ["temperature_2m_mean","precipitation_sum","wind_speed_10m_max"]
        values = get(f"weather-2026-{r.round}", "https://archive-api.open-meteo.com/v1/archive",
                     dict(latitude=r.lat, longitude=r.lng, start_date=r.weather_day,
                          end_date=r.weather_day, daily=",".join(fields), models="era5"))["daily"]
        assert values["time"] == [r.weather_day]
        observations.append([r.round] + [values[k][0] for k in fields])
    return pd.DataFrame(observations, columns=["round","temp","precip","wind"])


if __name__ == "__main__":
    refresh()

