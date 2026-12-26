"""Score a forecast only after it has been generated. Run to rebuild the season charts."""
import pandas as pd
from scipy.stats import spearmanr
from predict import DATA, INDEX, predict
from study.build import eligible


def score(year, rnd, forecast):
    archive = "season2026.parquet" if year == 2026 else "results.parquet"
    results = pd.read_parquet(DATA / archive, columns=["year", "round", "driver", "finish", "status"],
                              filters=[("year", "=", year), ("round", "=", rnd)])
    rows = forecast.merge(results[["driver", "status"]], on="driver", validate="1:1", how="left")
    actual = eligible(results)[["driver", "finish", "dnf"]]
    rows = rows.merge(actual, on="driver", how="left", validate="1:1")
    if rows.status.isna().any() or len(rows) != len(results):
        raise ValueError("The forecast field differs from the result archive.")
    valid = rows.dropna(subset=["finish"]).copy()
    # Preserve the original forecast positions, including picks that did not start.
    rows["error"] = rows.finish - rows.predicted_rank
    valid["grid_rank"] = rows.grid.rank(method="average").loc[valid.index]
    metrics = dict(year=year, round=rnd, race=INDEX.loc[(year,rnd),"name"],
                   drivers=len(valid), spearman=spearmanr(valid.finish,valid.predicted_rank).statistic,
                   grid_spearman=spearmanr(valid.finish,valid.grid_rank).statistic,
                   mae=rows.error.abs().mean(), grid_mae=(valid.grid_rank-valid.finish).abs().mean(),
                   podium=int(((valid.predicted_rank<=3) & (valid.finish<=3)).sum()),
                   exact=int(rows.error.eq(0).sum()))
    return rows, metrics


def replay(key):
    summary, table = predict(*key)
    _, metrics = score(*key, table)
    return dict(**metrics, training_races=summary["training_races"])


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=2) as workers:
        records = []
        for record in workers.map(replay, reversed(INDEX.index[1:].tolist())):
            records.append(record)
            if len(records) % 10 == 0:
                print(len(records), record["year"], record["round"], flush=True)
    pd.DataFrame(records).sort_values(["year","round"]).to_csv(
        DATA / "replay.csv", index=False, float_format="%.9g")

