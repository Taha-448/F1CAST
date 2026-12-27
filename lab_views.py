"""Academic views consume frozen reports only. No training, no network access."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn import metrics as sk
from sklearn.calibration import calibration_curve
from charts import finish
from predict import DATA

LAB = DATA/"lab"
WHITE,GRAY = "#ffffff","#a8a8a8"


def read(name):
    return pd.read_csv(LAB/(name+".csv"))


def plot(fig,key,height=390):
    st.plotly_chart(finish(fig,height),key=key,theme=None,
        config={"displaylogo":False,"toImageButtonOptions":{"scale":2,"filename":"F1CAST-"+key}})


def table(df):
    st.dataframe(df.round(4),width="stretch",hide_index=True)


def bars(df,x,y,key,small=False):
    data = df.sort_values(y,ascending=not small)
    fig = go.Figure(go.Bar(x=data[y],y=data[x],orientation="h",marker_color=WHITE,
        texttemplate="%{x:.4f}",textposition="outside",cliponaxis=False,
        hovertemplate="%{y} · %{x:.5f}<extra></extra>"))
    lo,hi = min(0,data[y].min()),max(0,data[y].max())
    pad = max(hi-lo,.01)*.22
    fig.update_xaxes(range=[lo-(pad if lo<0 else 0),hi+pad],title=y.replace("_"," "))
    fig.update_yaxes(type="category",dtick=1)
    plot(fig,key,max(270,34*len(df)+60))


def line(x,series,key,xlabel,ylabel):
    fig = go.Figure()
    for i,(name,y) in enumerate(series.items()):
        fig.add_scatter(x=x,y=y,name=name,mode="lines+markers",
                        line=dict(color=[WHITE,GRAY][i%2],dash="dot" if i else "solid"))
    fig.update_layout(xaxis_title=xlabel,yaxis_title=ylabel,legend=dict(orientation="h",y=1.17))
    plot(fig,key,350)


def compare():
    version = st.radio("Experiment",["Expanded study","Original benchmark"],horizontal=True)
    expanded = version.startswith("Expanded")
    pos = read("position") if expanded else pd.read_csv(DATA/"ranking.csv")
    dnf = read("classification") if expanded else pd.read_csv(DATA/"dnf.csv")
    st.subheader("Finishing order", anchor=False)
    metric = st.selectbox("Compare ranking models by",list(pos.columns[1:]))
    st.caption("Lower is better for MAE. All other ranking scores are higher-is-better. "
               "Winner, podium, exact, within-range and top-five scores are fractions.")
    bars(pos,"model",metric,"ranking",metric=="MAE")
    table(pos)
    st.subheader("Retirement risk", anchor=False)
    if expanded:
        method = st.radio("Threshold",["Validation","Default"],horizontal=True)
        dnf = dnf[dnf.method==method]
        st.caption("Default uses 0.50. Validation chooses an F1 threshold on earlier seasons. "
                   "Weighted variants give more weight to the minority class during training.")
    metric = st.selectbox("Compare classifiers by",[c for c in dnf if c not in
        ("model","method","threshold","TP","TN","FP","FN")])
    bars(dnf,"model",metric,"dnf",metric=="Brier")
    table(dnf)
    st.caption("Lower Brier scores indicate better probability forecasts. Higher discrimination scores are better.")
    if expanded:
        st.subheader("Chronological tuning", anchor=False)
        folds = read("tuning")
        chosen = st.selectbox("Model family",folds.model.unique())
        subset = folds[folds.model==chosen]
        summary = subset.groupby(["option","metric","parameters"],as_index=False).score.mean()
        line([2020,2021,2022,2023],{f"Option {k}":v.score for k,v in subset.groupby("option")},
             "tuning","Validation season",subset.metric.iloc[0])
        st.dataframe(summary,hide_index=True)


def explore():
    df = pd.read_parquet(LAB/"features.parquet")
    annual = df.groupby("year").agg(races=("round","nunique"),drivers=("driver","size"),rate=("dnf","mean"))
    for col,label,value in zip(st.columns(4),["Driver results","Grands Prix","Retirements","DNF rate"],
            [f"{len(df):,}",annual.races.sum(),df.dnf.sum(),f"{df.dnf.mean():.1%}"]):
        col.metric(label,value)
    a,b = st.columns(2)
    with a:
        st.subheader("Races by season", anchor=False)
        plot(go.Figure(go.Bar(x=annual.index,y=annual.races,marker_color=WHITE)),"races",305)
    with b:
        st.subheader("Retirement rate", anchor=False)
        plot(go.Figure(go.Scatter(x=annual.index,y=annual.rate,line_color=WHITE)).update_yaxes(tickformat=".0%"),"rates",305)
    driver = st.selectbox("Driver",["All drivers"]+sorted(df.driver.unique()))
    sub = df if driver=="All drivers" else df[df.driver==driver]
    a,b = st.columns(2)
    with a:
        st.subheader("Grid vs finish", anchor=False)
        plot(go.Figure(go.Histogram2d(x=sub.grid,y=sub.finish,colorscale=["#222","#fff"],
            xbins=dict(size=1),ybins=dict(size=1),colorbar_title="Count")).update_layout(
            xaxis_title="Grid (23 = unknown or pit)",yaxis_title="Finish",yaxis_autorange="reversed"),"grid")
    with b:
        st.subheader("Finish distribution", anchor=False)
        plot(go.Figure(go.Histogram(x=sub.finish,xbins=dict(size=1),marker_color=WHITE)).update_layout(
             xaxis_title="Finish",yaxis_title="Entries"),"distribution")
    st.subheader("Class balance", anchor=False)
    plot(go.Figure(go.Bar(x=["Finished","Retired"],y=[len(df)-df.dnf.sum(),df.dnf.sum()],
         text=[len(df)-df.dnf.sum(),df.dnf.sum()],textposition="inside",marker_color=[WHITE,GRAY])),"balance",235)
    st.subheader("Pre-race weather", anchor=False)
    weather = st.selectbox("Daily variable",["temp","precip","wind","humidity"])
    plot(go.Figure(go.Histogram(x=df.drop_duplicates(["year","round"])[weather],marker_color=WHITE))
         .update_layout(xaxis_title={"temp":"Temperature (°C)","precip":"Rain (mm)","wind":"Wind (km/h)",
         "humidity":"Humidity (%)"}[weather],yaxis_title="Races"),"weather",275)
    st.subheader("Missing values", anchor=False)
    coverage = read("coverage")
    bars(coverage[coverage.missing>0],"feature","missing","missing")
    table(coverage)
    st.subheader("Feature correlations", anchor=False)
    cols = st.multiselect("Numeric fields",df.select_dtypes("number").columns.tolist(),
        default=["grid","gap","form","team_form","prior_standing","risk_history","temp","finish","dnf"],max_selections=16)
    if len(cols)>=2:
        corr = df[cols].corr(method="spearman")
        plot(go.Figure(go.Heatmap(x=cols,y=cols,z=corr.values,zmin=-1,zmax=1,
              colorscale=["#151515","#777","#fff"],texttemplate="%{z:.2f}")),"correlation",520)
    st.caption("Spearman correlations range from −1 to +1.")


def insights():
    st.subheader("Feature importance", anchor=False)
    fi = read("importance")
    a,b = st.columns(2)
    model = a.selectbox("Estimator",fi.model.unique())
    metric = b.selectbox("Importance measure",["permutation","impurity_or_gain"])
    st.caption("Permutation measures the mean score drop over five shuffles. Ranking uses Spearman and DNF uses "
               "average precision. Native importance uses tree impurity or XGBoost gain.")
    selected = fi[fi.model==model]
    bars(selected.nlargest(15,metric),"feature",metric,"importance")
    st.subheader("Feature ablation", anchor=False)
    ab = read("ablation")
    mode = st.radio("Change to the feature set",["Add","Remove"],horizontal=True)
    family = st.selectbox("Ablation metric",["Spearman","MAE","NDCG","ROC_AUC","AP"])
    subset = ab[ab["mode"]==mode]
    st.caption("Add builds cumulatively from grid only. Remove omits one group from the full model. "
               "All rows use identical records and fixed XGBoost settings.")
    reference = float(ab[ab["mode"]=="Add"].iloc[-1][family])
    fig = go.Figure(go.Bar(x=subset.group,y=subset[family],marker_color=WHITE,texttemplate="%{y:.4f}"))
    fig.add_hline(y=reference,line_dash="dot",line_color=GRAY)
    plot(fig,"ablation")
    st.caption(f"Full model reference (dotted line) = {reference:.4f}.")
    table(subset)
    st.subheader("Learning curves", anchor=False)
    learn = read("learning")
    st.caption("Training ends in 2022. Validation uses 2023.")
    for col,key in zip(st.columns(2),["Spearman","AP"]):
        with col:
            line(learn.rows.unique(),{split:v[key] for split,v in learn.groupby("split")},
                 "learning-"+key,"Training entries",key)
    table(learn)


def errors():
    st.subheader("Performance by race condition", anchor=False)
    slices = read("slices")
    field = st.selectbox("Race metric",["Spearman","MAE","Winner","Podium","NDCG10","Exact","Within3","Top5"])
    pair = st.radio("Group by",["Rainfall","Retirements"],horizontal=True)
    labels = ["Wet","Dry"] if pair=="Rainfall" else ["High DNF","Low DNF"]
    fig = go.Figure()
    for label,color in zip(labels,[WHITE,GRAY]):
        data = slices[slices.condition==label]
        fig.add_bar(x=data.model,y=data[field],marker_color=color,name=f"{label} · {data.races.iloc[0]} races")
    st.caption("Wet means rain during the race." if pair=="Rainfall" else "High DNF means four or more retirements.")
    plot(fig.update_layout(legend=dict(orientation="h",y=1.15)),"conditions",465)
    table(slices[slices.condition.isin(labels)])
    st.subheader("DNF classification", anchor=False)
    scores = read("classification")
    a,b = st.columns(2)
    name = a.selectbox("Classifier",scores.model.unique())
    rule = b.selectbox("Decision threshold",["Validation","Default"])
    r = scores[(scores.model==name)&(scores.method==rule)].iloc[0]
    pred = read("predictions")
    y,prob = pred.dnf,pred["risk_"+name]
    for col,k in zip(st.columns(4),["Precision","Recall","F1","Brier"]):
        col.metric(k,f"{r[k]:.3f}")
    a,b = st.columns(2)
    with a:
        st.subheader(f"Confusion matrix at {r.threshold:.2f}", anchor=False)
        z = [[r.TN,r.FP],[r.FN,r.TP]]
        plot(go.Figure(go.Heatmap(z=z,x=["Predict finish","Predict DNF"],y=["Finished","Retired"],
             texttemplate="%{z}",textfont_size=22,colorscale=["#353535","#fafafa"],showscale=False))
             .update_yaxes(autorange="reversed"),"confusion",320)
    with b:
        st.subheader("Probability calibration", anchor=False)
        observed,estimated = calibration_curve(y,prob,n_bins=10,strategy="quantile")
        fig = go.Figure(go.Scatter(x=estimated,y=observed,line_color=WHITE))
        fig.add_shape(type="line",x0=0,y0=0,x1=1,y1=1,line=dict(color=GRAY,dash="dot"))
        plot(fig.update_layout(xaxis_title="Mean predicted risk",yaxis_title="Observed rate"),"calibration",320)
    st.caption("The diagonal marks perfect calibration.")
    fpr,tpr,_ = sk.roc_curve(y,prob)
    precision,recall,_ = sk.precision_recall_curve(y,prob)
    a,b = st.columns(2)
    with a:
        st.subheader(f"ROC curve · AUC {r.ROC_AUC:.3f}", anchor=False)
        fig = go.Figure(go.Scatter(x=fpr,y=tpr,mode="lines",line_color=WHITE))
        fig.add_shape(type="line",x0=0,y0=0,x1=1,y1=1,line=dict(color=GRAY,dash="dot"))
        plot(fig.update_layout(xaxis_title="False positive rate",yaxis_title="True positive rate"),"roc",340)
    with b:
        st.subheader(f"Precision–recall · AUC {r.PR_AUC:.3f}", anchor=False)
        fig = go.Figure(go.Scatter(x=recall,y=precision,mode="lines",line_color=WHITE))
        fig.add_hline(y=y.mean(),line_dash="dot",line_color=GRAY)
        plot(fig.update_layout(xaxis_title="Recall",yaxis_title="Precision"),"pr",340)
    table(scores[scores.model==name])
