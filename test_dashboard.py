"""Run with .venv-dashboard/Scripts/python test_dashboard.py."""
import pandas as pd
import numpy as np
from streamlit.testing.v1 import AppTest
from predict import DATA, INDEX, RANKINGS, ORIGINAL

app = AppTest.from_file("dashboard.py", default_timeout=90)
def check():
    app.run()
    assert not app.get("download_button")
    assert not any(getattr(w, "help", "") for w in app.selectbox)
    assert not app.exception, [e.value for e in app.exception]

def page(label):
    app.sidebar.radio[0].set_value(label)
    check()
    print(label, len(app.get("plotly_chart")),flush=True)

check()
assert app.session_state["selection"] == (2026,4)
assert len(app.sidebar.radio[0].options)==7
assert len(app.dataframe)==1 and len(app.get("plotly_chart"))==1
assert app.selectbox[2].value == "XGBoost Delta"
risks = app.session_state["run_data"][1].set_index("driver").dnf_probability.sort_index()
orders = set()
for model in RANKINGS:
    app.selectbox[2].set_value(model)
    check()
    summary, rows, _ = app.session_state["run_data"]
    assert summary["model"] == model and summary["training_races"] == 255, (model,summary)
    print(model,flush=True)
    assert sorted(rows.predicted_rank) == list(range(1,23))
    orders.add(tuple(rows.sort_values("predicted_rank").driver))
    pd.testing.assert_series_equal(risks, rows.set_index("driver").dnf_probability.sort_index())
    if model == "Starting Grid":
        assert rows.sort_values("predicted_rank").grid.is_monotonic_increasing
assert len(orders) > 2
page("Race Analysis")
assert app.selectbox[2].value == ORIGINAL
page("Race Predictor")
assert app.selectbox[2].value == ORIGINAL
season = pd.read_csv(DATA/"replay.csv")
assert list(zip(season.year,season["round"]))==INDEX.index[1:].tolist()
assert season.training_races.tolist()==list(range(1,len(INDEX)))
assert season.notna().all().all()
for year,rnd in [(2026,4),(2026,23),(2026,2),(2024,1),(2014,2)]:
    if app.selectbox[0].value!=year:
        app.selectbox[0].set_value(year)
        check()
    app.selectbox[1].set_value(rnd)
    check()
    s,rows,metrics=app.session_state["run_data"]
    expected=season[(season.year==year)&(season["round"]==rnd)].iloc[0]
    assert (s["year"],s["round"])==(year,rnd)
    assert s["training_races"]==expected.training_races
    for k in ["mae","spearman","exact","podium","grid_mae"]:
        assert np.isclose(metrics[k],expected[k]), (s,k,expected[k],metrics[k])
    assert np.isclose((rows.finish-rows.grid.rank()).abs().mean(), metrics["grid_mae"])
app.button[0].click()
check()
page("Race Analysis")
assert len(app.get("plotly_chart"))==4
page("Season Analysis")
app.main.radio[0].set_value("Mean absolute error")
check()
page("Model Comparison")
assert len(app.get("plotly_chart"))==3
app.main.radio[0].set_value("Original benchmark")
check()
page("Dataset Explorer")
assert len(app.get("plotly_chart"))==8
page("Model Insights")
app.main.radio[0].set_value("Remove")
app.selectbox[1].set_value("impurity_or_gain")
check()
page("Error Analysis")
app.main.radio[0].set_value("Retirements")
app.selectbox[1].set_value("XGBoost DNF weighted")
check()
assert len(app.get("plotly_chart"))==5
page("Race Predictor")
assert app.session_state["selection"] == (2014,2)
print("All seven dashboard views passed.")
