"""Extra source records and causal features for the ML lab."""
from pathlib import Path
import numpy as np
import pandas as pd
from study.download import api, csv
from study.build import KEY, RACE
from scripts.metadata import get_circuit_metadata

ROOT = Path(__file__).resolve().parent
GROUPS = {
    "Grid": ["grid"],
    "History": ["form","risk_history","team_form","team_risk","distance_history","team",
                "driver_gain","team_gain","consistency","experience","reliability","podium_rate","era"],
    "Qualifying": ["gap","teammate_gap","sprint"],
    "Standings": ["prior_standing","points_before"],
    "Pit stops": ["pit_history","team_pit_seconds"],
    "Circuit": ["lat","lng","circuit","stress","abrasion","overtake_diff","altitude_m","speed_cat",
                "brake_severity","downforce","circuit_starts","circuit_form"],
    "Weather": ["temp","precip","wind","humidity"],
}
FEATURES = sum(GROUPS.values(), [])


def duration(value):
    if not value:
        return np.nan
    parts = str(value).split(":")
    return sum(float(p)*60**i for i,p in enumerate(reversed(parts)))


def source_data():
    races = csv("races").query("2014 <= year <= 2024")[["raceId"]+RACE]
    drivers = csv("drivers")[["driverId","driverRef"]].rename(columns={"driverRef":"driver"})
    points = csv("driver_standings").merge(races).merge(drivers)[KEY+["points"]]
    pit = csv("pit_stops").merge(races).merge(drivers)[KEY+["milliseconds"]]
    pit["seconds"] = pit.pop("milliseconds") / 1000
    sprints = set(csv("sprint_results").raceId)
    weekends = races.assign(sprint=races.raceId.isin(sprints).astype(int))[RACE+["sprint"]]
    p, stops, s = [], [], []
    for year in (2025,2026):
        for r in api("races",year):
            n = int(r["round"])
            s.append([year,n,int("Sprint" in r)])
            for group in api(f"{n}/driverstandings",year):
                for row in group["DriverStandings"]:
                    p.append([year,n,row["Driver"]["driverId"],float(row["points"])])
            for group in api(f"{n}/pitstops",year):
                for stop in group["PitStops"]:
                    stops.append([year,n,stop["driverId"],duration(stop["duration"])])
    points = pd.concat([points,pd.DataFrame(p,columns=points.columns)])
    pit = pd.concat([pit,pd.DataFrame(stops,columns=pit.columns)])
    weekends = pd.concat([weekends,pd.DataFrame(s,columns=weekends.columns)])
    # Exclude unusually long stoppages such as red flags from typical pit-lane times.
    avg = pit[pit.seconds.between(1,120)].groupby(KEY).seconds.mean().reset_index()
    # Join standings only from the previous completed round.
    points["round"] += 1
    entries = pd.concat([pd.read_parquet(ROOT/f,columns=KEY) for f in ("results.parquet","season2026.parquet")])
    out = entries.merge(points,on=KEY,how="left",validate="1:1").merge(avg,on=KEY,how="left",validate="1:1")
    out = out.merge(weekends,on=RACE,validate="m:1")
    out["points_before"] = out.pop("points").fillna(0)
    assert len(out)==len(entries)
    out.to_parquet(ROOT/"supplement.parquet",index=False)


def enrich(frame):
    df = frame.merge(pd.read_parquet(ROOT/"supplement.parquet"),on=KEY,how="left",validate="1:1")
    weather = pd.read_csv(ROOT/"climate.csv",usecols=RACE+["humidity"])
    df = df.merge(weather,on=RACE,how="left",validate="m:1").sort_values(KEY).reset_index(drop=True)
    df["era"] = pd.cut(df.year,[2013,2016,2021,2025,2030],labels=False)
    df["gain"] = df.grid-df.finish
    df["podium"] = (df.finish<=3).astype(float)
    driver = df.groupby("driver")
    df["experience"] = driver.cumcount()
    df["consistency"] = driver.finish.transform(lambda v:v.shift().rolling(5,min_periods=2).std())
    df["driver_gain"] = driver.gain.transform(lambda v:v.shift().rolling(5,min_periods=1).mean())
    df["podium_rate"] = driver.podium.transform(lambda v:v.shift().rolling(5,min_periods=1).mean())
    circuit = df.groupby(["driver","lat","lng"])
    df["circuit_starts"] = circuit.cumcount()
    df["circuit_form"] = circuit.finish.transform(lambda v:v.shift().expanding().mean())
    by_team = RACE+["team"]
    mates = df.groupby(by_team).gap
    df["teammate_gap"] = df.gap-(mates.transform("sum")-df.gap)/(mates.transform("count")-1).replace(0,np.nan)
    history = df.groupby(by_team,as_index=False).agg(gain=("gain","mean"),pit=("seconds","mean"),risk=("dnf","mean"))
    for col,src,n in [("team_gain","gain",5),("team_pit_seconds","pit",10),("reliability","risk",10)]:
        history[col] = history.groupby("team")[src].transform(lambda v:v.shift().rolling(n,min_periods=1).mean())
    history["reliability"] = 1-history.reliability
    df = df.merge(history.drop(columns=["gain","pit","risk"]),on=by_team,validate="m:1")
    for col in GROUPS["Circuit"][3:-2]:
        df[col] = df.circuit.map(lambda name:get_circuit_metadata(name)[col])
    return df.drop(columns=["seconds","gain","podium"])


if __name__=="__main__":
    source_data()

