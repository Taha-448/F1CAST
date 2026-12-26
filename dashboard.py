"""Local F1CAST dashboard. Launch with F1CAST.cmd or streamlit run dashboard.py."""
import pandas as pd
import streamlit as st
import charts
from predict import INDEX, DATA, predict, save
from replay import score

st.set_page_config(page_title="F1CAST | Race predictor", page_icon="🏁", layout="wide")
st.markdown("""
<style>
.stMainBlockContainer {max-width:1460px;padding:2.4rem 3.7% 4rem}
header[data-testid="stHeader"] {background:transparent;height:2rem}
.wordmark {font:italic 950 2.2rem Arial;letter-spacing:-2px;color:#f3f6fc}
.wordmark b {color:#ff495a}
.kicker {color:#94a5bc; font:600 .75rem Arial;letter-spacing:.14em;margin-left:1.5rem}
[data-testid="stMetric"] {padding:.75rem 1rem;border:1px solid #263349;border-radius:12px;background:#121b2a}
[data-testid="stMetricValue"] {font-weight:650;font-size:1.7rem}
[data-baseweb="tab-list"] {gap:1.6rem}
[data-baseweb="tab"] p {font-weight:600}
[data-testid="stBaseButton-primary"] {font-weight:650}
h2,h3 {letter-spacing:-.025em}
@media(max-width:700px){.kicker {display:none}.stMainBlockContainer{padding-top:3rem}}
</style>
<div class="wordmark"><b>F1</b>CAST<span class="kicker">GRAND PRIX  /  PREDICTION LAB</span></div>
""",unsafe_allow_html=True)


def chart(fig, slug):
    st.plotly_chart(fig, theme=None, key=slug, config={"displaylogo":False,
        "toImageButtonOptions":{"format":"png","filename":f"F1CAST-{slug}","scale":2}})


def download(data, label, slug):
    st.download_button(label, data.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"F1CAST-{slug}.csv", mime="text/csv", on_click="ignore")


def metrics(items):
    for col, (name,value) in zip(st.columns(len(items)),items):
        col.metric(name,value)


def display(rows, actual=False):
    table = pd.DataFrame({"Pick":rows.predicted_rank, "Code":rows.code,
        "Driver":rows.driver.str.replace("_"," ").str.title(),
        "Team":rows.team.str.replace("_"," ").str.title(),
        "Grid":rows.grid.mask(rows.grid>22).astype("Int64")})
    if actual:
        table["Actual"] = rows.finish.astype("Int64")
        table["Error"] = rows.error.astype("Int64")
        table["Status"] = rows.status
    table["DNF risk"] = rows.dnf_probability*100

    def color(row):
        result = {k:"" for k in row.index}
        result["Team"] = "color: "+charts.TEAMS.get(rows.at[row.name,"team"],"#d2daeb")
        if row.Pick <= 3:
            result["Pick"] = "color: "+["#ffd26f","#d6e1ef","#eea478"][int(row.Pick)-1]
        if actual and pd.notna(row.Error):
            result["Error"] = "color: "+charts.severity(row.Error)
        return pd.Series(result)
    st.dataframe(table.style.apply(color,axis=1),hide_index=True,width="stretch",
        height=38+len(table)*30,row_height=30,
        column_config={"DNF risk":st.column_config.NumberColumn(format="%.1f%%"),
                       "Error":st.column_config.NumberColumn(format="%+d")})


one,two,three = st.columns([1,3,1.15],vertical_alignment="bottom")
years = sorted(INDEX.index.get_level_values(0).unique().tolist(),reverse=True)
year = one.selectbox("Season",years)
options = {r:f"{INDEX.loc[(y,r),'name']}  ·  Round {r:02d}" for y,r in INDEX.index[1:] if y==year}
rnd = two.selectbox("Grand Prix",list(options),format_func=options.get,
                    index=3 if year==2026 else 0,key=f"race-{year}")
request = three.button("Predict race",type="primary",width="stretch")
key = year,rnd
if request or st.session_state.get("selection") != key:
    with st.spinner(f"Training on {INDEX.index.get_loc(key)} earlier races…"):
        summary, prediction = predict(year,rnd)
        save(summary,prediction)
        # Do not read target outcomes until both predictions have been made.
        rows, report = score(year,rnd,prediction)
        st.session_state.run_data = summary, rows, report
        st.session_state.selection = key

s, rows, m = st.session_state.run_data
tag = f"{year}-R{rnd:02d}"
last = INDEX.loc[(s['last_year'],s['last_round']),'name']
st.caption(f"{pd.Timestamp(s['date']):%d %B %Y}   •   {s['training_races']} training races through "
           f"{s['last_year']} {last}   •   {s['training_rows']:,} driver records")
predictor, analysis, season, comparison = st.tabs(
    ["Race Predictor","Race Analysis","Season Analysis","Model Comparison"])

with predictor:
    st.subheader("Predicted podium")
    podium = rows.head(3)
    metrics([(f"P{r.predicted_rank}  ·  {r.team.replace('_',' ').title()}",
              r.driver.replace("_"," ").title()) for r in podium.itertuples()])
    left,right = st.columns([1.65,1],gap="large")
    with left:
        st.subheader("Finishing order")
        display(rows)
        download(rows[["predicted_rank","driver","code","team","grid","dnf_probability"]].assign(
            year=year,round=rnd),"Download prediction CSV",tag+"-prediction")
    with right:
        st.subheader("Retirement risk")
        chart(charts.risk(rows),tag+"-risk")
    st.caption("Changing the race retrains both XGBoost models. Predict race repeats the fit. "
               "Risk scores are estimates. A blank grid slot indicates an unknown or pit-lane start.")

with analysis:
    metrics([("Spearman",f"{m['spearman']:.3f}"),("Mean error",f"{m['mae']:.2f} places"),
             ("Podium picks",f"{m['podium']} / 3"),("Exact picks",f"{m['exact']} / {m['drivers']}")])
    diff = m["mae"]-m["grid_mae"]
    st.write(f"Using the starting grid alone gave a mean error of **{m['grid_mae']:.2f}** places. "
             f"XGBoost’s error was **{abs(diff):.2f} {'higher' if diff>0 else 'lower'}**." if abs(diff)>.005
             else "The model and the starting grid had the same mean error to two decimals.")
    left,right = st.columns(2,gap="large")
    with left:
        st.subheader("Predicted vs actual")
        st.caption("The dashed line shows perfect predictions. Each point is a driver.")
        chart(charts.scatter(rows),tag+"-scatter")
    with right:
        st.subheader("Error by driver")
        st.caption("Positive means the driver finished worse than predicted. Green dots are exact picks.")
        chart(charts.errors(rows),tag+"-errors")
    st.caption("Green = exact  ·  Yellow = 1–2 places  ·  Orange = 3–5  ·  Red = 6 or more")
    st.subheader("Race classification")
    display(rows,True)
    st.caption("Retirements count in the recorded order. Drivers excluded by the study have no "
               "actual rank or error. Their original prediction stays in place.")
    download(rows.assign(year=year,round=rnd),"Download comparison CSV",tag+"-comparison")
    st.subheader("Position changes")
    focus = st.multiselect("Highlight drivers",rows.code.tolist(),default=rows.code.head(3).tolist(),
                           key=tag+"-focus")
    chart(charts.movement(rows,focus),tag+"-movement")
    st.caption("Lines stop at the prediction for unscored entrants. Position 23 represents an unknown grid slot.")
    with st.expander("Compare DNF risk with retirements"):
        st.caption("Red bars mark drivers who retired.")
        chart(charts.risk(rows,True),tag+"-observed-risk")

with season:
    st.subheader(f"{year} season")
    st.caption("Each point uses a separate fit through the previous race. This view covers the entire selected season.")
    season_data = pd.read_csv(DATA/"replay.csv").query("year == @year").copy()
    metrics([("Grands Prix",len(season_data)),("Mean Spearman",f"{season_data.spearman.mean():.3f}"),
        ("Mean error",f"{season_data.mae.mean():.2f} places"),
        ("Podium overlap",f"{season_data.podium.mean()/3:.1%}")])
    measure = st.radio("Performance measure",["Spearman correlation","Mean absolute error"],horizontal=True)
    metric = "mae" if measure.startswith("Mean") else "spearman"
    wins = ((season_data.mae < season_data.grid_mae) if metric=="mae" else
            (season_data.spearman > season_data.grid_spearman))
    st.write(f"XGBoost beat the grid in **{wins.sum()} of {len(wins)} races**. "
             + ("Lower is better." if metric=="mae" else "Higher is better."))
    chart(charts.season_plot(season_data,metric),f"{year}-{metric}")
    if year==2014:
        st.caption("The 2014 opener has no prior training data and is omitted.")
    download(season_data,"Download season CSV",f"{year}-season")

with comparison:
    st.subheader("Course benchmark  ·  2024–2025")
    st.write("Training covers 2014–2023. All approaches use the same 48 test races. "
             "The selector above uses a fresh fit for each round, so its scores can differ.")
    for filename,title,explanation in [
        ("ranking","Finishing position","XGBoost has the lowest mean error. The grid recovers more podium finishers."),
        ("dnf","Retirement risk","XGBoost has the highest PR-AUC, but false alarms remain common. "
         "Thresholds were selected on 2022–2023 races.")]:
        data = pd.read_csv(DATA/f"{filename}.csv")
        st.subheader(title)
        st.dataframe(data.rename(columns={"model":"Model"}).style.format(precision=4),
                     hide_index=True,width="stretch")
        st.caption(explanation)
        download(data,"Download "+title.lower()+" CSV",filename)
    st.caption("Lower MAE is better. Higher Spearman, NDCG, podium overlap, ROC-AUC, PR-AUC, "
               "F1 and average precision (AP) are better. Podium overlap is a fraction.")
st.caption("F1CAST   /   FastF1 · Ergast & Jolpica · Open-Meteo ERA5   •   Hover over a chart to save a PNG.")

