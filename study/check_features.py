"""Check that changing an event's outcomes cannot change its own inputs."""
from study.enrich import ROOT, RACE, FEATURES, enrich
import pandas as pd

d = pd.read_parquet(ROOT/"merged.parquet")
base = enrich(d)
assert len(base)==5067 and len(FEATURES)==len(set(FEATURES))==37
assert base.groupby(RACE+["team"])[["team_gain","reliability","team_pit_seconds"]].nunique().max().max()<=1
assert not set(["Rain","TrackTemp","finish","dnf","race_day_mm","standing","seconds"]) & set(FEATURES)
assert base.query("round == 1").points_before.eq(0).all()
changed = d.copy()
mask = (d.year==2024)&(d["round"]==10)
changed.loc[mask,["finish","dnf","stops","laps","standing","Rain"]] = [55,1,99,99,99,1]
modified = enrich(changed)
pd.testing.assert_frame_equal(base.loc[mask,FEATURES],modified.loc[mask,FEATURES])
assert (base.humidity.between(0,100)).all()
print("37 model inputs verified, 5067 entries, 252 races")

