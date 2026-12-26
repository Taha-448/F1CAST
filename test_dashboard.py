"""Run with the dashboard environment from the repository root."""
from streamlit.testing.v1 import AppTest
from predict import INDEX
from replay import score
import pandas as pd
import numpy as np

app = AppTest.from_file("dashboard.py",default_timeout=120).run()
assert not app.exception, app.exception
assert [t.label for t in app.tabs] == ["Race Predictor","Race Analysis","Season Analysis","Model Comparison"]
assert len(app.get("plotly_chart")) == 6
assert len(app.dataframe)==4
assert len(app.get("download_button"))==5
assert app.session_state["selection"]==(2026,4)
season = pd.read_csv("study/replay.csv")
assert list(zip(season.year, season["round"])) == INDEX.index[1:].tolist()
assert season.training_races.tolist()==list(range(1,len(INDEX)))
assert season.notna().all().all()
for year,rnd in [(2026,4),(2026,23),(2026,2),(2024,1),(2014,2)]:
    if app.selectbox[0].value!=year:
        app.selectbox[0].set_value(year).run()
    app.selectbox[1].set_value(rnd).run()
    assert not app.exception,app.exception
    s,rows,metrics=app.session_state["run_data"]
    expected=season[(season.year==year)&(season["round"]==rnd)].iloc[0]
    assert (s["year"],s["round"])==(year,rnd)
    assert s["training_races"]==expected.training_races
    for k in ["mae","spearman","exact","podium","grid_mae"]:
        assert np.isclose(metrics[k],expected[k]), (s,k,expected[k],metrics[k])
    print(year,rnd,metrics["mae"],flush=True)
    full_grid = rows.grid.rank(method="average")
    assert np.isclose((rows.finish-full_grid).abs().mean(), metrics["grid_mae"])
app.radio[0].set_value("Mean absolute error").run()
app.button[0].click().run()
assert not app.exception,app.exception
print("All four views and prediction controls passed.")

