"""Recalculate key scores from the frozen predictions, independent of training code."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

LAB = Path(__file__).resolve().parent / "lab"


def read(name):
    return pd.read_csv(LAB/(name+".csv"))


df = read("predictions")
assert len(df)==945 and df.dnf.sum()==100 and set(df.year)=={2024,2025}
assert not df.duplicated(["year","round","driver"]).any()
pos = read("position")
assert len(pos)==9
for row in pos.itertuples():
    errors, correlations, winners = [], [], []
    for _, race in df.groupby(["year","round"]):
        ranks = race["rank_"+row.model]
        assert sorted(ranks)==list(range(1,len(race)+1))
        errors.append((ranks-race.finish).abs().mean())
        correlations.append(ranks.corr(race.finish,method="spearman"))
        winners.append(ranks.idxmin()==race.finish.idxmin())
    assert len(errors)==48
    assert np.allclose([np.mean(errors),np.mean(correlations),np.mean(winners)],
                       [row.MAE,row.Spearman,row.Winner])
scores = read("classification")
assert len(scores)==14
for row in scores.itertuples():
    p = df["risk_"+row.model]
    assert p.between(0,1).all()
    assert np.allclose([brier_score_loss(df.dnf,p),average_precision_score(df.dnf,p),roc_auc_score(df.dnf,p)],
                       [row.Brier,row.AP,row.ROC_AUC])
    labels = p>=row.threshold
    assert (labels & (df.dnf==1)).sum()==row.TP
    assert (labels & (df.dnf==0)).sum()==row.FP
    assert (row.TN+row.FP,row.FN+row.TP)==(845,100)
assert len(read("ablation"))==14
assert len(read("importance"))==4*37
folds = read("tuning")
assert set(folds.validation)=={2020,2021,2022,2023}
assert len(folds)==64 and not folds.duplicated(["model","option","validation"]).any()
assert read("slices").groupby("model").races.sum().eq(96).all()
print("Verified 48 test races, 9 ranking methods, 14 classifier settings and 64 validation entries.")
