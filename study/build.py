"""Assemble the frozen study cohort separately from the daily live system."""
import numpy as np
import pandas as pd
if __package__:
    from .download import csv, api, calendar
else:
    from download import csv, api, calendar

RACE = ["year", "round"]
KEY = RACE + ["driver"]
COLUMNS = KEY + ["code", "team", "grid", "finish", "status", "laps", "q1", "stops", "standing"]


def historical():
    keys = ["raceId", "driverId"]
    results = csv("results").merge(csv("races").query("2014 <= year <= 2024"), on="raceId")
    results = results.merge(csv("drivers")[["driverId", "driverRef", "code"]])
    results = results.merge(csv("constructors")[["constructorId", "constructorRef"]])
    results = results.merge(csv("status"), on="statusId")
    results = results.merge(csv("qualifying")[keys + ["q1"]], how="left", on=keys, validate="1:1")
    results = results.merge(csv("pit_stops").groupby(keys).size().rename("stops"), how="left", on=keys)
    standings = csv("driver_standings")[keys + ["position"]].rename(columns={"position": "standing"})
    results = results.merge(standings, on=keys, how="left")
    return results.rename(columns=dict(driverRef="driver", constructorRef="team", positionOrder="finish"))[COLUMNS]


def recent(year=2025, rounds=range(1, 25)):
    q, stops, standing = {}, {}, {}
    for race in api("qualifying", year):
        for row in race["QualifyingResults"]:
            q[int(race["round"]), row["Driver"]["driverId"]] = row.get("Q1")
    for n in rounds:
        print("Collecting", year, n, flush=True)
        for race in api(f"{n}/pitstops", year):
            for row in race["PitStops"]:
                key = n, row["driverId"]
                stops[key] = stops.get(key, 0) + 1
        for table in api(f"{n}/driverstandings", year):
            for row in table["DriverStandings"]:
                standing[n, row["Driver"]["driverId"]] = int(row.get("position", 23))
    rows = []
    for race in api("results", year):
        n = int(race["round"])
        for row in race["Results"]:
            driver = row["Driver"]
            key = n, driver["driverId"]
            rows.append([year, *key, driver["code"], row["Constructor"]["constructorId"],
                         int(row["grid"]), int(row["position"]), row["status"], int(row["laps"]),
                         q.get(key), stops.get(key, 0), standing.get(key)])
    return pd.DataFrame(rows, columns=COLUMNS)


def assemble():
    sport = pd.concat([historical(), recent()], ignore_index=True)
    sport["stops"] = sport.stops.fillna(0)
    sport = sport.merge(calendar(), on=RACE, validate="m:1").sort_values(KEY).reset_index(drop=True)
    assert not sport.duplicated(KEY).any()
    sport.to_parquet("study/results.parquet", index=False)
    ff = pd.read_parquet("data/raw/pro_f1_raw.parquet").rename(columns=dict(
        Season="year", Round="round", Driver="code"))
    ff = ff.query("2018 <= year <= 2025")
    df = sport.merge(ff[RACE + ["code", "LapsCompleted", "TrackTemp", "Rain", "Circuit"]],
                     on=RACE + ["code"], how="left", validate="1:1")
    print(df.groupby("year").agg({"round":"nunique", "driver":"size", "LapsCompleted":"count", "q1":"count"}))
    assert df.query("year >= 2018").LapsCompleted.notna().all()
    print(df.query("year >= 2018 and LapsCompleted.isna()")[KEY + ["code"]].head(12))
    return df


def build():
    df = assemble()
    df = df.merge(pd.read_csv("study/weather.csv"), on=RACE, how="left", validate="m:1")
    assert df.groupby("year")["round"].nunique().tolist() == [19,19,21,20,21,21,17,22,22,22,24,24]
    assert df[["temp","wind","precip"]].notna().all().all()
    assert (pd.to_datetime(df.date) - pd.to_datetime(df.weather_day)).dt.days.eq(2).all()
    df = make_features(eligible(df))
    df.to_parquet("study/merged.parquet", index=False)
    print(df.groupby(df.year > 2023).dnf.agg(["size","sum","mean"]), df.gap.describe())


def eligible(df):
    """Call only on the completed history, never to choose the prediction field."""
    # Exclude withdrawals, failures to start and administrative exclusions from both tasks.
    exclude = df.status.str.contains("withdr|disqualified|did not|excluded|non.qual|illness|injur|107%", case=False)
    df = df[~exclude].copy()
    df["dnf"] = (~df.status.str.fullmatch(r"Finished|\+\d+ Laps?|Lapped",case=False)).astype(int)
    df["finish"] = df.groupby(RACE).finish.rank(method="dense").astype(int)
    return df


def make_features(df):
    """Input can end with an unlabeled field. Shift all outcome-based history."""
    df = df.sort_values(KEY).reset_index(drop=True)
    df["grid"] = df.grid.mask(df.grid <= 0, 23)
    seconds = pd.to_timedelta("00:" + df.q1, errors="coerce").dt.total_seconds()
    df["gap"] = seconds - seconds.groupby([df.year,df["round"]]).transform("min")
    df["circuit"] = df.Circuit.fillna(df.location)
    df["lap_share"] = df.LapsCompleted.fillna(df.laps) / df.groupby(RACE).laps.transform("max").clip(lower=1)
    for col, name in [("finish","form"), ("stops","pit_history"), ("lap_share","distance_history"), ("dnf","risk_history")]:
        df[name] = df.groupby("driver")[col].transform(lambda s: s.shift().rolling(5, min_periods=1).mean())
    df["prior_standing"] = df.groupby(["year","driver"]).standing.shift()
    team = df.groupby(RACE + ["team"], as_index=False).agg(team_form=("finish","mean"), team_risk=("dnf","mean"))
    for col in ["team_form","team_risk"]:
        team[col] = team.groupby("team")[col].transform(lambda s: s.shift().rolling(5,min_periods=1).mean())
    df = df.merge(team, on=RACE + ["team"], validate="m:1")
    return df


if __name__ == "__main__":
    build()
