"""Select a single Grand Prix and refit both models on strictly earlier races."""
import argparse
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

from scripts.metadata import get_circuit_metadata
from study.build import RACE, KEY, eligible, make_features
from study.evaluate import BOOST, encode

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "study"
INDEX = pd.read_csv(DATA / "races.csv").set_index(RACE).sort_index()
# This allowlist is also applied to the selected race before feature construction.
ENTRY = KEY + ["code", "team", "grid", "q1", "location", "lat", "lng",
               "date", "weather_day", "temp", "precip", "wind", "Circuit"]
RESULT = ["finish", "status", "laps", "LapsCompleted", "stops", "standing"]


def load_through(year, rnd):
    """Read a prefix of the race archive. Only the historical rows need results."""
    key = year, rnd
    if key not in INDEX.index:
        raise ValueError(f"No Grand Prix in {year} at round {rnd}.")
    if key == INDEX.index[0]:
        raise ValueError("2014 round 1 has no previous race in this dataset.")
    prior = [[("year", "<", year)], [("year", "=", year), ("round", "<", rnd)]]
    current = [("year", "=", year), ("round", "=", rnd)]
    outcomes = ["finish", "status", "laps", "stops", "standing"]
    base = KEY + ["code", "team", "grid", "q1", "location", "lat", "lng", "date"]
    weather = ["weather_day", "temp", "precip", "wind"]
    history = pd.read_parquet(DATA / "results.parquet", filters=prior, columns=base + outcomes)
    if year == 2026:
        season = DATA / "season2026.parquet"
        earlier = pd.read_parquet(season, filters=prior, columns=base + outcomes + weather)
        target = pd.read_parquet(season, filters=current, columns=base + weather)
    else:
        target = pd.read_parquet(DATA / "results.parquet", filters=current, columns=base)
        history = pd.concat([history, target], ignore_index=True)
    df = history.merge(pd.read_csv(DATA / "weather.csv"), on=RACE, validate="m:1")
    if year == 2026:
        df = pd.concat([df, earlier, target], ignore_index=True)
    # FastF1 lap counts only for completed races, never the requested race.
    ff = pd.read_parquet(ROOT / "data/raw/pro_f1_raw.parquet",
                         columns=["Season","Round","Driver","LapsCompleted","Circuit"],
                         filters=[[("Season","<",year)], [("Season","=",year),("Round","<",rnd)]])
    ff = ff.rename(columns={"Season":"year", "Round":"round", "Driver":"code"})
    return df.merge(ff, on=RACE + ["code"], how="left", validate="1:1")


def split(frame, year, rnd):
    key = year, rnd
    if key not in INDEX.index or key == INDEX.index[0]:
        raise ValueError("Choose a listed race with at least one earlier Grand Prix.")
    before = (frame.year < year) | ((frame.year == year) & (frame["round"] < rnd))
    selected = (frame.year == year) & (frame["round"] == rnd)
    train = eligible(frame.loc[before, ENTRY + RESULT].copy())
    # Never use finishing status to remove a target driver, even for an old race.
    field = frame.loc[selected, ENTRY].copy()
    # A wider archive may contain FastF1 labels first published with results.
    field["Circuit"] = field["location"]
    if field.empty or field.grid.isna().all():
        raise ValueError("The selected race has no available starting grid.")
    expected = INDEX.index[:INDEX.index.get_loc(key)]
    actual = pd.MultiIndex.from_frame(train[RACE].drop_duplicates())
    if set(actual) != set(expected):
        raise ValueError(f"Training history is incomplete. Missing rounds: {list(expected.difference(actual))}")
    df = pd.concat([train, field], ignore_index=True)
    if df.duplicated(KEY).any():
        raise ValueError("Duplicate driver in race data.")
    if not (pd.to_datetime(df.date) - pd.to_datetime(df.weather_day)).dt.days.eq(2).all():
        raise ValueError("Missing or incorrectly dated weather record.")
    df = make_features(df)
    for col in ["stress", "abrasion", "overtake_diff", "altitude_m"]:
        df[col] = df.circuit.map(lambda name: get_circuit_metadata(name)[col])
    target = (df.year == year) & (df["round"] == rnd)
    return df.loc[~target].reset_index(drop=True), df.loc[target].reset_index(drop=True)


def predict(year, rnd, *, frame=None):
    """No model, preprocessing state or predictions are reused between requests."""
    if frame is None:
        frame = load_through(year, rnd)
    train, field = split(frame, year, rnd)
    x, xt = encode(train, field)
    reg = XGBRegressor(**BOOST).fit(x, train.finish)
    clf = XGBClassifier(**BOOST).fit(x, train.dnf)
    result = field[["code", "driver", "team", "grid"]].copy()
    result["predicted_rank"] = pd.Series(reg.predict(xt)).rank(method="first").astype(int)
    result["dnf_probability"] = clf.predict_proba(xt)[:, 1]
    result = result.sort_values("predicted_rank").reset_index(drop=True)
    result["grid"] = result.grid.astype(int)
    races = train[RACE].drop_duplicates()
    last_year, last_round = map(int, races.iloc[-1])
    summary = dict(year=year, round=rnd, name=INDEX.loc[(year,rnd),"name"],
                   date=INDEX.loc[(year,rnd),"date"], training_races=len(races),
                   season_races=int((races.year == year).sum()), training_rows=len(train),
                   last_year=last_year, last_round=last_round)
    return summary, result


def save(summary, table):
    folder = ROOT / "logs" / "selected"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{summary['year']}_R{summary['round']:02d}.csv"
    table.assign(**summary).to_csv(path, index=False, float_format="%.8f")
    return path


def describe(s):
    return (f"{s['training_races']} races through {s['last_year']} R{s['last_round']}  |  "
            f"{s['training_rows']:,} training rows  |  {s['season_races']} earlier races in {s['year']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int)
    parser.add_argument("--round", type=int)
    parser.add_argument("--list", action="store_true", help="List available races")
    args = parser.parse_args()
    if args.list:
        races = INDEX.iloc[1:].reset_index()
        if args.season:
            races = races[races.year == args.season]
        print(races.to_string(index=False))
    elif args.season is None and args.round is None:
        from study.selector import launch
        launch(INDEX, predict, describe, save)
    elif None in (args.season, args.round):
        parser.error("Provide both --season and --round or neither for the desktop selector.")
    else:
        try:
            summary, table = predict(args.season, args.round)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"{args.season} R{args.round}  {summary['name']}  {summary['date']}")
        print(describe(summary))
        print(table.to_string(index=False, formatters={"dnf_probability": "{:.1%}".format}))
        print("Saved", save(summary, table))


if __name__ == "__main__":
    main()

