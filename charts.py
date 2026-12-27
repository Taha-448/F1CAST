"""Plotly charts used by the race dashboard views."""
import plotly.graph_objects as go

WHITE, SILVER, TEXT, GRID = "#ffffff","#ababab","#f6f6f6","#393939"


def severity(value):
    n = abs(value)
    return "#ffffff" if n == 0 else "#cdcdcd" if n <= 2 else "#999999" if n <= 5 else "#787878"


def finish(fig, height, **options):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", height=height,
                      margin=dict(l=20,r=28,t=18,b=20), font=dict(color=TEXT,size=13),
                      hoverlabel=dict(bgcolor="#303030"), **options)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor="#aaaaaa", automargin=True)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#aaaaaa", automargin=True)
    if any(trace.type == "bar" and trace.orientation == "h" for trace in fig.data):
        fig.update_yaxes(ticklabelstandoff=10)
    return fig


def risk(rows, observed=False):
    ordered = rows.sort_values("dnf_probability")
    colors = [WHITE if observed and r.dnf == 1 else SILVER for r in ordered.itertuples()]
    fig = go.Figure(go.Bar(y=ordered.code, x=ordered.dnf_probability, orientation="h",
        marker_color=colors, texttemplate="%{x:.1%}", textposition="outside",
        cliponaxis=False, customdata=ordered.status if observed else ordered.team,
        hovertemplate="%{y} · %{x:.1%}<br>%{customdata}<extra></extra>"))
    fig.update_xaxes(tickformat=".0%",range=[0,max(.1,ordered.dnf_probability.max()*1.29)])
    fig.update_yaxes(type="category",dtick=1)
    return finish(fig, 27*len(rows)+72)


def scatter(rows):
    group = rows.dropna(subset=["finish"])
    n = len(rows)
    fig = go.Figure(go.Scatter(x=[1,n], y=[1,n], mode="lines",
        line=dict(color="#aaaaaa", dash="dash"), hoverinfo="skip"))
    fig.add_scatter(x=group.finish, y=group.predicted_rank, text=group.code,
        mode="markers+text", textposition="top center", textfont_size=10,
        marker=dict(size=10,color=[severity(e) for e in group.error]),
        hovertemplate="%{text}<br>Actual P%{x} · Predicted P%{y}<extra></extra>")
    fig.update_xaxes(title="Actual position",range=[0,n+1],dtick=2,tick0=1,
                     side="bottom",showline=True,linecolor=SILVER,zeroline=False)
    # Rank 1 belongs at the top. Draw the frame at the edges, not through rank zero.
    fig.update_yaxes(title="Predicted position",range=[n+1,-.5],dtick=2,tick0=1,
                     side="left",showline=True,linecolor=SILVER,zeroline=False)
    return finish(fig,525,showlegend=False)


def errors(rows):
    d = rows.dropna(subset=["finish"]).sort_values("error")
    limit = max(2,d.error.abs().max()+2)
    fig = go.Figure(go.Bar(x=d.error,y=d.code,orientation="h",
        marker_color=[severity(v) for v in d.error], text=[f"{int(v):+d}" if v else "" for v in d.error],
        textposition="outside",cliponaxis=False,hovertemplate="%{y} · %{x:+d} places<extra></extra>"))
    hits = d[d.error==0]
    fig.add_scatter(x=hits.error,y=hits.code,mode="markers",marker=dict(size=9,color=severity(0)),
                    hovertemplate="%{y} · Exact<extra></extra>")
    fig.update_xaxes(range=[-limit,limit],title="Actual minus predicted position")
    fig.update_yaxes(dtick=1,type="category")
    return finish(fig,525,showlegend=False)


def movement(rows, focus):
    fig = go.Figure()
    for r in rows.sort_values("code",key=lambda s:s.isin(focus).astype(int)).itertuples():
        selected = not focus or r.code in focus
        values = [r.grid, r.predicted_rank, r.finish]
        fig.add_scatter(x=["Grid","Prediction","Result"],y=values,
            mode="lines+markers+text" if selected else "lines",
            text=[r.code]*3, textposition=["middle left","top center","middle right"],
            textfont_size=11, opacity=1 if selected else .18,
            line=dict(width=2.6 if selected else 1,color=["#fff","#bbb","#888"][int(r.predicted_rank)%3]),
            hovertemplate=r.code+" · %{x} P%{y}<extra></extra>")
    fig.update_xaxes(side="top",type="category",range=[-.23,2.23])
    fig.update_yaxes(range=[max(len(rows),rows.grid.max())+1,0],dtick=1,tick0=1)
    return finish(fig,625,showlegend=False)


def season_plot(df,metric):
    fig = go.Figure()
    names = df.race.str.replace(" Grand Prix","",regex=False)
    for label,col,color in [("XGBoost",metric,WHITE), ("Starting grid","grid_"+metric,SILVER)]:
        fig.add_scatter(x=df["round"],y=df[col],name=label,mode="lines+markers",
                        customdata=df.race,marker_size=7,line=dict(color=color,width=2,dash="solid" if col==metric else "dot"),
                        hovertemplate="R%{x} · %{customdata}<br>"+label+"   %{y:.3f}<extra></extra>")
    fig.update_xaxes(tickmode="array",tickvals=df["round"],ticktext=names,tickangle=-48)
    fig.update_yaxes(title="Spearman correlation" if metric=="spearman" else "Mean absolute error (places)")
    return finish(fig,485,legend=dict(orientation="h",y=1.12))

