"""Chronological experiments. Run python -m study.lab from the project root."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn import metrics as m
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor, XGBRanker, XGBClassifier
from study.enrich import ROOT, FEATURES, GROUPS, enrich, RACE

OUT = ROOT/"lab"
OUT.mkdir(exist_ok=True)
SEED = 42
TREE = dict(random_state=SEED,n_jobs=2)
RF = [dict(n_estimators=80,min_samples_leaf=5,max_depth=9),
      dict(n_estimators=120,min_samples_leaf=12,max_depth=6)]
XG = [dict(n_estimators=140,max_depth=3,learning_rate=.05),
      dict(n_estimators=80,max_depth=2,learning_rate=.08)]
REG = {"Ridge": (Ridge,[dict(alpha=10),dict(alpha=100)]),
       "Random forest": (RandomForestRegressor,RF), "XGBoost": (XGBRegressor,XG),
       "Ranker": (XGBRanker,XG)}
CLF = {"Logistic": (LogisticRegression,[dict(C=.1),dict(C=1)]),
       "Forest DNF": (RandomForestClassifier,RF),"XGBoost DNF": (XGBClassifier,XG),
       "MLP": (MLPClassifier,[dict(hidden_layer_sizes=(16,),learning_rate_init=.002),
                             dict(hidden_layer_sizes=(24,8),learning_rate_init=.001)])}
MODELS = {**REG,**CLF}


def write(name, records):
    d = pd.DataFrame(records)
    d.to_csv(OUT/(name+".csv"),index=False,float_format="%.9g")
    return d


def encode(train, valid, columns=FEATURES):
    cats = [c for c in columns if c in ("team","circuit")]
    nums = [c for c in columns if c not in cats]
    transformer = ColumnTransformer([
        ("num",make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),
                             StandardScaler()),nums),
        ("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cats)])
    a = transformer.fit_transform(train)
    b = transformer.transform(valid)
    names = nums.copy()
    if cats:
        for col,levels in zip(cats,transformer.named_transformers_["cat"].categories_):
            names.extend([col]*len(levels))
    return a,b,np.array(names)


def fit(name, option, train, x, balanced=False, delta=False):
    cls, configs = MODELS[name]
    opts = configs[option].copy()
    if name=="Logistic":
        opts.update(max_iter=1000)
    elif name=="MLP":
        opts.update(random_state=SEED,max_iter=500,tol=.001,alpha=.1)
    elif name!="Ridge":
        opts.update(TREE)
    if balanced:
        if name=="XGBoost DNF":
            opts["scale_pos_weight"] = (1-train.dnf.mean())/train.dnf.mean()
        else:
            opts["class_weight"] = "balanced"
    if name=="Ranker":
        sizes = train.groupby(RACE,sort=False).size().to_numpy()
        return cls(objective="rank:ndcg",**opts).fit(x,np.repeat(sizes,sizes)-train.finish,group=sizes)
    y = train.dnf if name in CLF else train.finish - (train.grid if delta else 0)
    return cls(**opts).fit(x,y)


def ranks(frame, scores):
    return pd.Series(np.asarray(scores),index=frame.index).groupby(
        [frame.year,frame["round"]]).rank(method="first").to_numpy()


def rho(df, values):
    pr = ranks(df,values)
    sq = (df.finish.to_numpy()-pr)**2
    n = df.groupby(RACE).finish.transform("size").to_numpy()
    return 1-(6*sq/(n*(n*n-1))).sum()/df.groupby(RACE).ngroups


def tune(train):
    records = []
    for year in range(2020,2024):
        past = train[train.year<year]
        valid = train[train.year==year]
        x, v, _ = encode(past,valid)
        for name,(_,configs) in MODELS.items():
            for i,params in enumerate(configs):
                model = fit(name,i,past,x)
                if name in CLF:
                    score = m.average_precision_score(valid.dnf,model.predict_proba(v)[:,1])
                else:
                    score = rho(valid,model.predict(v)*(-1 if name=="Ranker" else 1))
                records.append(dict(model=name,option=i,validation=year,score=score,
                    metric="AP" if name in CLF else "Spearman",parameters=json.dumps(params)))
        print("Validation",year,flush=True)
    results = write("tuning",records)
    averages = results.groupby(["model","option"]).score.mean().unstack()
    return averages.idxmax(axis=1).to_dict()


def stacked(train,x,test,v,opts):
    # The first two seasons warm up the classifier. Each later season is unseen at scoring.
    prob = np.full(len(train),np.nan)
    for year in sorted(train.loc[train.year >= 2016, "year"].unique()):
        past = train[train.year<year]
        valid = train[train.year==year]
        a,b,_ = encode(past,valid)
        model = fit("XGBoost DNF",0,past,a)
        prob[train.year==year] = model.predict_proba(b)[:,1]
    final = fit("XGBoost DNF",0,train,x).predict_proba(v)[:,1]
    # XGBoost treats warm-up probabilities as missing, retaining all race groups.
    ranker = fit("Ranker",opts["Ranker"],train,np.column_stack([x,prob]))
    return -ranker.predict(np.column_stack([v,final]))


def position_metrics(test,predictions):
    detail = []
    for name,values in predictions.items():
        tmp = test.assign(pred=ranks(test,values))
        for (y,r),g in tmp.groupby(RACE):
            actual, pred = g.finish.to_numpy(), g.pred.to_numpy()
            err = abs(actual-pred)
            rel = len(g)-actual
            detail.append(dict(model=name,year=y,round=r,Spearman=np.corrcoef(actual,pred)[0,1],
                MAE=err.mean(),NDCG=m.ndcg_score([rel],[-pred]),NDCG10=m.ndcg_score([rel],[-pred],k=10),
                Winner=int(pred[actual.argmin()]==1),Podium=((actual<=3)&(pred<=3)).sum()/3,
                Exact=(err==0).mean(),Within1=(err<=1).mean(),Within3=(err<=3).mean(),
                Top5=((actual<=5)&(pred<=5)).sum()/5))
    d = write("by_race",detail)
    cols = list(d.columns[3:])
    write("position",d.groupby("model",as_index=False)[cols].mean())
    rain = test.groupby(RACE).agg(wet=("Rain","max"),retired=("dnf","sum")).reset_index()
    assert rain.wet.notna().all()
    race_day = pd.read_csv(ROOT/"climate.csv")[RACE+["race_day_mm"]]
    write("conditions",rain.merge(race_day,on=RACE,validate="1:1"))
    df = d.merge(rain,on=RACE,validate="m:1")
    slices = []
    for label,mask in [("Wet",df.wet==1),("Dry",df.wet==0),("High DNF",df.retired>=4),("Low DNF",df.retired<4)]:
        part = df[mask].groupby("model",as_index=False)[cols].mean()
        slices.append(part.assign(condition=label,races=int(mask.sum()/len(predictions))))
    write("slices",pd.concat(slices))


def classification(test, prob, threshold, name, method):
    y = test.dnf
    pred = prob>=threshold
    tn,fp,fn,tp = m.confusion_matrix(y,pred,labels=[0,1]).ravel()
    precision,recall,_ = m.precision_recall_curve(y,prob)
    return dict(model=name,method=method,threshold=threshold,ROC_AUC=m.roc_auc_score(y,prob),
                PR_AUC=m.auc(recall,precision),AP=m.average_precision_score(y,prob),
                F1=m.f1_score(y,pred,zero_division=0),Precision=tp/max(tp+fp,1),Recall=tp/(tp+fn),
                Specificity=tn/(tn+fp),Balanced_accuracy=m.balanced_accuracy_score(y,pred),
                Brier=m.brier_score_loss(y,prob),TN=tn,FP=fp,FN=fn,TP=tp)


def importance(name,model,test,x,names):
    def metric(a):
        if name in CLF:
            return m.average_precision_score(test.dnf,model.predict_proba(a)[:,1])
        return rho(test,model.predict(a))
    base = metric(x)
    rng = np.random.default_rng(SEED)
    for feature in FEATURES:
        mask = names==feature
        deltas = []
        for _ in range(5):
            work = x.copy()
            work[:,mask] = x[rng.permutation(len(x))][:,mask]
            deltas.append(base-metric(work))
        yield dict(model=name,feature=feature,impurity_or_gain=model.feature_importances_[mask].sum(),
                    permutation=np.mean(deltas),std=np.std(deltas))


def run():
    d = enrich(pd.read_parquet(ROOT/"merged.parquet"))
    train = d[d.year<=2023].reset_index(drop=True)
    test = d[d.year.between(2024,2025)].reset_index(drop=True)
    assert len(train)==4122 and len(test)==945 and not set(["Rain","race_day_mm","dnf","finish"]) & set(FEATURES)
    write("coverage",pd.DataFrame({"feature":FEATURES,"observed":d[FEATURES].count().values,
          "missing":d[FEATURES].isna().sum().values,"coverage":d[FEATURES].notna().mean().values}))
    d[["year","round","driver","finish","dnf"]+FEATURES].to_parquet(OUT/"features.parquet",index=False)
    opts = tune(train)
    print("Selected",opts,flush=True)
    x,v,names = encode(train,test)
    estimates = {"Grid":test.grid}
    fitted = {}
    for name in REG:
        model = fit(name,opts[name],train,x)
        estimates[name] = model.predict(v)*(-1 if name=="Ranker" else 1)
        if name!="Ranker":
            fitted[name] = model
            estimates[name+" delta"] = fit(name,opts[name],train,x,delta=True).predict(v)+test.grid
    estimates["Two-stage ranker"] = stacked(train,x,test,v,opts)
    position_metrics(test,estimates)
    out = test[RACE+["driver","finish","dnf"]].copy()
    for name,values in estimates.items():
        out["rank_"+name] = ranks(test,values)
    scores = []
    for name in CLF:
        for weighted in ([False,True] if name!="MLP" else [False]):
            validation = []
            for year in [2022,2023]:
                prior, valid = train[train.year<year], train[train.year==year]
                a,b,_ = encode(prior,valid)
                validation.extend(fit(name,opts[name],prior,a,weighted).predict_proba(b)[:,1])
            y = train.loc[train.year>=2022,"dnf"]
            thresholds = np.arange(1,100)/100
            t = thresholds[np.argmax([m.f1_score(y,np.array(validation)>=k,zero_division=0) for k in thresholds])]
            model = fit(name,opts[name],train,x,weighted)
            prob = model.predict_proba(v)[:,1]
            variant = name+(" weighted" if weighted else "")
            if not weighted:
                fitted[name] = model
            out["risk_"+variant] = prob
            for kind,cut in [("Default",.5),("Validation",t)]:
                scores.append(classification(test,prob,cut,variant,kind))
    write("classification",scores)
    write("predictions",out)
    print("Scored holdout",flush=True)
    experiments(train,test)
    rows = []
    for name in ["XGBoost","Random forest","XGBoost DNF","Forest DNF"]:
        rows.extend(importance(name,fitted[name],test,v,names))
    write("importance",rows)
    print("Completed",flush=True)


def experiments(train,test):
    # Hold XGBoost hyperparameters fixed to isolate the change in inputs.
    rows = []
    groups = list(GROUPS)
    for kind in ["Add","Remove"]:
        for i,group in enumerate(groups):
            active = groups[:i+1] if kind=="Add" else [k for k in groups if k!=group]
            cols = sum([GROUPS[k] for k in active],[])
            x,v,_ = encode(train,test,cols)
            scores = fit("XGBoost",0,train,x).predict(v)
            prob = fit("XGBoost DNF",0,train,x).predict_proba(v)[:,1]
            frame = test.assign(pred=ranks(test,scores))
            ndcg = []
            for _,g in frame.groupby(RACE):
                ndcg.append(m.ndcg_score([(len(g)-g.finish).values],[-g.pred.values]))
            mae = (frame.finish-frame.pred).abs().groupby([frame.year,frame["round"]]).mean().mean()
            rows.append(dict(mode=kind,group=group,features=len(cols),Spearman=rho(test,scores),MAE=mae,
                        NDCG=np.mean(ndcg),ROC_AUC=m.roc_auc_score(test.dnf,prob),AP=m.average_precision_score(test.dnf,prob)))
    write("ablation",rows)
    rows = []
    valid = train[train.year==2023]
    for start in [2021,2019,2017,2014]:
        past = train[train.year.between(start,2022)]
        x,v,_ = encode(past,valid)
        reg = fit("XGBoost",0,past,x)
        clf = fit("XGBoost DNF",0,past,x)
        for split,frame,features in [("Training",past,x),("Validation",valid,v)]:
            rows.append(dict(start=start,rows=len(past),split=split,
                             Spearman=rho(frame,reg.predict(features)),
                             AP=m.average_precision_score(frame.dnf,clf.predict_proba(features)[:,1])))
    write("learning",rows)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()

