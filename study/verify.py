"""Check chronology without relying on the feature builder's rolling transforms."""
from collections import defaultdict
from pathlib import Path
import pandas as pd
import numpy as np

base = Path("study")
df = pd.read_parquet(base / "merged.parquet")
pred = pd.read_csv(base / "predictions.csv")
keys = ["year","round","driver"]
expected = df.query("year >= 2024")[keys + ["dnf","finish"]].reset_index(drop=True)
pd.testing.assert_frame_equal(expected, pred[expected.columns], check_dtype=False)
assert len(pred) == 945 and pred.dnf.sum() == 100
assert len(df) == 5067 and df.groupby(keys[:2]).ngroups == 252
assert (pd.to_datetime(df.date) - pd.to_datetime(df.weather_day)).dt.days.eq(2).all()
assert not df.duplicated(keys).any()
history, teams = defaultdict(list), defaultdict(list)
for _, race in df.groupby(keys[:2]):
    for row in race.itertuples():
        prior = history[row.driver][-5:]
        assert np.isclose(row.form, np.mean(prior) if prior else np.nan, equal_nan=True)
        history[row.driver].append(row.finish)
    for team, rows in race.groupby("team"):
        prior = teams[team][-5:]
        means = np.mean(prior, axis=0) if prior else [np.nan, np.nan]
        assert np.allclose(rows[["team_form","team_risk"]], means, equal_nan=True)
        teams[team].append([rows.finish.mean(), rows.dnf.mean()])
for _, race in pred.groupby(keys[:2]):
    for col in pred.filter(regex="^rank_"):
        assert sorted(race[col]) == list(range(1, len(race)+1))
assert pred.filter(regex="^risk_").map(lambda x: 0 <= x <= 1).all().all()
print("Verified cohort, weather dates, lagged features, labels, ranks and DNF probabilities.")

