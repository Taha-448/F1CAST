"""Run F1CAST.cmd or streamlit run dashboard.py."""
import pandas as pd
import streamlit as st
import charts
import lab_views
from predict import INDEX, DATA, predict, save, RANKINGS
from replay import score

st.set_page_config(page_title="F1CAST | Dashboard",layout="wide",initial_sidebar_state="expanded")
st.markdown("""<style>
.stMainBlockContainer {max-width:1480px;padding:2.2rem 3% 4rem}
header[data-testid="stHeader"] {background:transparent;height:2rem}
[data-testid="stSidebar"] {border-right:1px solid #ccc}
[data-testid="stSidebarHeader"] {height:2.2rem;min-height:2.2rem;padding-block:0}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {padding:0 .85rem}
.bar,.brand {height:2.8rem;display:flex;align-items:center;border-bottom:1px solid #d6d6d6}
button[aria-label^="Download as CSV"],button[title="Download as CSV"] {display:none!important}
[data-testid="stSidebar"] [role="radiogroup"] {gap:.35rem;padding-top:.75rem}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:.6rem .75rem;border-radius:2px;width:100%}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#e4e4e4}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#d8d8d8;font-weight:700}
[data-testid="stSidebar"] [role="radiogroup"] label>div:first-child {display:none}
[data-testid="stSidebar"] [role="radiogroup"] label p {font-size:.95rem}
[data-testid="stMetric"],[data-testid="stPlotlyChart"] {background:#191919;border-radius:2px;color:white;overflow:hidden}
[data-testid="stSidebar"],[data-testid="stMetric"],[data-testid="stPlotlyChart"],
[data-testid="stDataFrame"],[data-baseweb="select"] > div,button {
    box-shadow:none!important;
    text-shadow:none!important;
    transition:none!important;
}
button:focus-visible,[data-baseweb="select"]:focus-within {outline:2px solid #555;outline-offset:2px}
[data-testid="stMetric"] {padding:.85rem 1.05rem}
[data-testid="stMetric"] * {color:#fafafa!important}
[data-testid="stMetricLabel"] p {font-size:.85rem}
[data-testid="stMetricValue"] {font-size:1.68rem;font-weight:650;letter-spacing:-.02em}
[data-testid="stBaseButton-primary"] {background:#141414;color:white;border:1px solid #111;font-weight:600}
h1,h2,h3 {letter-spacing:-.035em}
h1 {font-size:2rem!important;padding:0 0 .3rem!important}
h3 {font-size:1.2rem!important}
.bar {justify-content:space-between;font-size:.82rem;color:#555}
.brand{font-size:1.45rem;font-weight:800;letter-spacing:-.045em}
</style>""", unsafe_allow_html=True)
PAGES = ["Race Predictor","Race Analysis","Season Analysis","Model Comparison",
         "Dataset Explorer","Model Insights","Error Analysis"]
with st.sidebar:
    st.markdown('<div class="brand">F1CAST</div>', unsafe_allow_html=True)
    page = st.radio("Navigation",PAGES,label_visibility="collapsed",key="page")
st.markdown('<div class="bar"><span>Dashboard &nbsp; / &nbsp; '+page+
            '</span><span>Formula 1</span></div>',unsafe_allow_html=True)
st.title(page, anchor=False)
if page in PAGES[3:]:
    {"Model Comparison":lab_views.compare,"Dataset Explorer":lab_views.explore,
     "Model Insights":lab_views.insights,"Error Analysis":lab_views.errors}[page]()
    st.stop()


def chart(fig, slug):
    st.plotly_chart(fig, theme=None, key=slug, config={"displaylogo":False,
        "toImageButtonOptions":{"format":"png","filename":f"F1CAST-{slug}","scale":2}})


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
        shade = "#191919" if row.name % 2 else "#252525"
        result = {k:"background-color: "+shade+"; color: #f6f6f6" for k in row.index}
        if row.Pick <= 3:
            result["Pick"] = "background-color: #484848; color: #ffffff"
        if actual and pd.notna(row.Error):
            result["Error"] = "color: #111111; background-color: "+charts.severity(row.Error)
        return pd.Series(result)
    st.dataframe(table.style.apply(color,axis=1),hide_index=True,width="stretch",
        height=38+len(table)*30,row_height=30,
        column_config={"DNF risk":st.column_config.NumberColumn(format="%.1f%%"),
                       "Error":st.column_config.NumberColumn(format="%+d")})


if page == "Season Analysis":
    one = st.columns([1,3])[0]
else:
    one,two,choice,three = st.columns([1,2.6,2,1.3],vertical_alignment="bottom")
years = sorted(INDEX.index.get_level_values(0).unique().tolist(),reverse=True)
year = one.selectbox("Season",years,index=years.index(st.session_state.get("selection",(2026,4))[0]))
if page != "Season Analysis":
    options = {r:f"{INDEX.loc[(y,r),'name']}  ·  Round {r:02d}" for y,r in INDEX.index[1:] if y==year}
    rnd = two.selectbox("Grand Prix",list(options),format_func=options.get,
                        index=list(options).index(st.session_state.selection[1]) if "selection" in st.session_state and st.session_state.selection[0]==year else (3 if year==2026 else 0),key=f"race-{year}")
    previous = st.session_state.get("ranking", RANKINGS[0])
    model = choice.selectbox("Ranking model", RANKINGS, index=RANKINGS.index(previous), key='ranking_widget')
    request = three.button("Predict race",type="primary",width="stretch")
    key = year,rnd
    if request or st.session_state.get("selection") != key or st.session_state.get("ranking") != model:
        with st.spinner(f"Training on {INDEX.index.get_loc(key)} earlier races…"):
            summary, prediction = predict(year,rnd,model=model)
            save(summary,prediction)
            # Do not read target outcomes until both predictions have been made.
            rows, report = score(year,rnd,prediction)
            st.session_state.run_data = summary, rows, report
            st.session_state.selection = key
            st.session_state.ranking = model

    _, rows, m = st.session_state.run_data
    tag = f"{year}-R{rnd:02d}-" + model.lower().replace(" ", "-")
if page == "Race Predictor":
    st.subheader("Predicted podium", anchor=False)
    podium = rows.head(3)
    metrics([(f"P{r.predicted_rank}  ·  {r.team.replace('_',' ').title()}",
              r.driver.replace("_"," ").title()) for r in podium.itertuples()])
    left,right = st.columns([1.65,1],gap="large")
    with left:
        st.subheader("Finishing order", anchor=False)
        display(rows)
    with right:
        st.subheader("Retirement risk", anchor=False)
        chart(charts.risk(rows),tag+"-risk")
    st.caption("A blank grid slot means an unknown position or a pit-lane start.")

elif page == "Race Analysis":
    metrics([("Spearman",f"{m['spearman']:.3f}"),("Mean error",f"{m['mae']:.2f} places"),
             ("Podium picks",f"{m['podium']} / 3"),("Exact picks",f"{m['exact']} / {m['drivers']}")])
    left,right = st.columns(2,gap="large")
    with left:
        st.subheader("Predicted vs actual", anchor=False)
        chart(charts.scatter(rows),tag+"-scatter")
        st.caption("Each dot is a driver. The diagonal marks a perfect prediction.")
    with right:
        st.subheader("Error by driver", anchor=False)
        chart(charts.errors(rows),tag+"-errors")
        st.caption("Positive means worse than predicted, negative means better. White dots mark exact picks.")
    st.subheader("Race classification", anchor=False)
    display(rows,True)
    st.caption("Blank results indicate unscored drivers.")
    st.subheader("Position changes", anchor=False)
    focus = st.multiselect("Highlight drivers",rows.code.tolist(),default=rows.code.head(3).tolist(),
                           key=tag+"-focus")
    chart(charts.movement(rows,focus),tag+"-movement")
    st.caption("Lines stop at the prediction for unscored entrants. Position 23 represents an unknown grid slot.")
    with st.expander("Compare DNF risk with retirements"):
        st.caption("White bars mark drivers who retired.")
        chart(charts.risk(rows,True),tag+"-observed-risk")

elif page == "Season Analysis":
    st.subheader(f"{year} season · Original XGBoost", anchor=False)
    season_data = pd.read_csv(DATA/"replay.csv").query("year == @year").copy()
    metrics([("Grands Prix",len(season_data)),("Mean Spearman",f"{season_data.spearman.mean():.3f}"),
        ("Mean error",f"{season_data.mae.mean():.2f} places"),
        ("Podium overlap",f"{season_data.podium.mean()/3:.1%}")])
    measure = st.radio("Performance measure",["Spearman correlation","Mean absolute error"],horizontal=True)
    metric = "mae" if measure.startswith("Mean") else "spearman"
    st.caption("Lower is better." if metric=="mae" else "Higher is better.")
    chart(charts.season_plot(season_data,metric),f"{year}-{metric}")
