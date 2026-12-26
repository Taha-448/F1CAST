"""Fixed chronological benchmark. Run python study/evaluate.py from the root."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.metadata import get_circuit_metadata
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, f1_score, ndcg_score, roc_auc_score, precision_recall_curve, auc
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRanker, XGBRegressor

OUT = Path("study")
RACE = ["year", "round"]
NUM = ["grid", "gap", "temp", "precip", "wind", "form", "risk_history", "team_form",
       "team_risk", "distance_history", "pit_history", "prior_standing", "lat", "lng", "stress", "abrasion", "overtake_diff", "altitude_m"]
CAT = ["team", "circuit"]
FOREST = dict(n_estimators=250, min_samples_leaf=8, n_jobs=4, random_state=42)
BOOST = dict(n_estimators=140, learning_rate=.05, max_depth=3, random_state=42, n_jobs=4)


def encode(train, test):
    transform = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                  StandardScaler()), NUM),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
    return transform.fit_transform(train), transform.transform(test)


def evaluate():
    df = pd.read_parquet(OUT / "merged.parquet").sort_values(RACE + ["driver"])
    for feature in ["stress", "abrasion", "overtake_diff", "altitude_m"]:
        df[feature] = df.circuit.map(lambda name: get_circuit_metadata(name)[feature])
    train = df.query("2014 <= year <= 2023").reset_index(drop=True)
    test = df.query("2024 <= year <= 2025").reset_index(drop=True)
    assert (train.groupby(RACE).ngroups, test.groupby(RACE).ngroups) == (204, 48)
    assert not df.duplicated(RACE + ["driver"]).any()
    assert df.groupby(RACE + ["team"]).team_form.nunique().max() == 1
    assert df.groupby(RACE).finish.apply(lambda s: sorted(s) == list(range(1, len(s)+1))).all()
    x, xt = encode(train, test)
    predictions = test[RACE + ["driver", "grid", "finish", "dnf"]].copy()
    scores = {"Grid": test.grid.to_numpy()}
    for name, model in [("Ridge", Ridge(alpha=10)), ("Random Forest", RandomForestRegressor(**FOREST)),
                        ("XGBoost", XGBRegressor(**BOOST))]:
        scores[name] = model.fit(x, train.finish).predict(xt)
    sizes = train.groupby(RACE).size().to_numpy()
    relevance = np.repeat(sizes, sizes) - train.finish.to_numpy()
    ranker = XGBRanker(objective="rank:ndcg", **BOOST)
    ranker.fit(x, relevance, group=sizes)
    scores["XGBRanker"] = -ranker.predict(xt)
    rows = []
    for name, values in scores.items():
        # Input order is driver ID, independent of outcomes. Break ties deterministically.
        predictions["rank_" + name] = pd.Series(values).groupby([test.year, test["round"]]).rank(method="first")
        for (year, rnd), group in predictions.groupby(RACE):
            y, pred = group.finish.to_numpy(), group["rank_" + name].to_numpy()
            rows.append([name, year, rnd, spearmanr(y, pred).statistic, abs(y-pred).mean(),
                         ndcg_score([(len(y)-y)], [-pred]), ((y <= 3) & (pred <= 3)).sum()/3])
    detail = pd.DataFrame(rows, columns=["model","year","round","Spearman","MAE","NDCG","Podium"])
    detail.to_csv(OUT / "by_race.csv", index=False)
    position = detail.groupby("model",sort=False).mean().drop(columns=RACE)
    position.to_csv(OUT / "ranking.csv")
    print(position)

    # Lock decision thresholds on the last two training seasons before refitting.
    early, valid = train.query("year <= 2021"), train.query("year >= 2022")
    a, b = encode(early, valid)
    rows = []
    for name, model in [("Logistic", LogisticRegression(max_iter=1500)),
                        ("Random Forest", RandomForestClassifier(**FOREST)),
                        ("XGBoost", XGBClassifier(**BOOST)),
                        ("MLP", MLPClassifier(hidden_layer_sizes=(24, 8), alpha=.1, max_iter=600,
                                              early_stopping=False, random_state=42, tol=.001))]:
        pv = model.fit(a, early.dnf).predict_proba(b)[:,1]
        grid = np.arange(.05, .51, .01)
        threshold = grid[np.argmax([f1_score(valid.dnf, pv >= t) for t in grid])]
        prob = model.fit(x, train.dnf).predict_proba(xt)[:,1]
        predictions["risk_" + name] = prob
        precision, recall, _ = precision_recall_curve(test.dnf, prob)
        rows.append([name, roc_auc_score(test.dnf, prob), auc(recall, precision),
                     f1_score(test.dnf, prob >= threshold), threshold, average_precision_score(test.dnf, prob)])
    risk = pd.DataFrame(rows, columns=["model","ROC-AUC","PR-AUC","F1","threshold","AP"])
    print(risk)
    risk.to_csv(OUT / "dnf.csv", index=False)
    predictions.to_csv(OUT / "predictions.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    evaluate()

