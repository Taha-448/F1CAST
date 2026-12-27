# F1CAST | Formula 1 finishing order and retirement risk

Once qualifying and the starting grid are known, can machine learning predict the finishing order better than the grid alone? F1CAST also estimates each driver's risk of retiring from the race (DNF).

[Final results and model comparisons](study/EXPERIMENTS.md) · [Data sources and merge](study/SOURCES.md) · [Study code](study/lab.py) · [Interactive predictor](predict.py)

## Findings

We trained on 4,122 driver entries from 2014–2023 and tested on 945 entries across the same 48 Grands Prix in 2024–2025. The expanded study compares nine approaches to finishing order and seven DNF classifier variants.

| Goal | Recommended model | Evidence from the test period |
| --- | --- | --- |
| Predict the full finishing order | XGBoost Delta | Spearman 0.7285 and mean absolute error 2.9245 places, compared with 0.7036 and 3.0159 for the grid |
| Estimate retirement probabilities | Unweighted XGBoost | Lowest Brier score (0.0958). At a 0.14 threshold, it caught 81 of 100 retirements but also flagged 558 finishers |
| Rank drivers by retirement risk | Weighted XGBoost | Highest ROC-AUC (0.6210) and PR-AUC (0.1786), with larger probability errors |

**The advantage depends on the question.** XGBoost Delta beat the grid on rank correlation in 27 of 48 races. For winner picks, the grid led 28 to 25. The DNF scores are useful for comparing relative risk, but individual alerts produced many false positives.

## Which results am I looking at?

| Dashboard view | Training and evaluation |
| --- | --- |
| Model Comparison → Expanded study | Primary comparison. Fit on 2014–2023 using 37 inputs. Keep weights fixed through 2024–2025 and update historical features after each race. |
| Model Comparison → Original benchmark | Earlier 20-input experiment on the same seasons. Retained for comparison. |
| Race Predictor and Race Analysis | Refit on all eligible earlier races, including earlier rounds of 2026 for a 2026 selection. The ranking dropdown defaults to XGBoost Delta. Displayed DNF probabilities come from the original XGBoost classifier. |
| Season Analysis | 274 saved replays using Original XGBoost, each with its own training cutoff. Changing the race model leaves these results unchanged. |

The [final report](study/EXPERIMENTS.md) contains the comparison tables, metric definitions, limitations and reproduction instructions. The [editable presentation](submission/F1CAST-slides.pptx) includes speaker notes and sources. The [PDF slides](submission/F1CAST-slides.pdf) show the same 11 slides. The [4 minute 12 second video](submission/F1CAST-walkthrough.mp4) shows the code in VS Code, a live dashboard replay and the model comparisons. It includes on-screen captions and a [timestamped transcript](submission/transcript.md). Export future slide revisions from PowerPoint. The legacy renderer in `submission/render.py` would overwrite the current submission files with earlier materials.

## Open the Streamlit dashboard

On a new computer, follow [dashboard setup](#dashboard-setup-on-another-windows-computer) first. Double-click **F1CAST** on the Windows desktop or run **F1CAST.cmd** in this folder. The launcher starts a local server on [127.0.0.1:8561](http://127.0.0.1:8561/f1cast/) and opens the default browser. Reopening it uses the same server. Closing the tab leaves the server available. In VS Code with the Python Debugger extension, select **F1CAST dashboard** and press F5.

Select a season, Grand Prix and ranking model. Changing any selection reruns the prediction using earlier races. **XGBoost Delta** is the dashboard default. It predicts finish minus grid, adds the change to each starting position and sorts the field.

Choose direct or Delta versions of XGBoost, Random Forest or Ridge, either ranker, Starting Grid or Original XGBoost. Expanded models use settings selected from complete validation years before the chosen season or the first preset if none are available. The two-stage ranker has no historical risk input during the first two seasons.

**Predict race** repeats the fit. Use the sidebar to switch between seven views.

- **Race Predictor** shows podium picks, predicted order and DNF risk.
- **Race Analysis** compares the forecast with actual results after fitting. Inspect the scatter plot, signed errors, sortable classification and driver movement. Positive errors mean a worse finish than predicted.
- **Season Analysis** compares each race with the starting grid using correlation or mean absolute error. It uses [274 stored replays](study/replay.csv) generated with separate training cutoffs. Rebuild with `python replay.py` after changing the model or data.
- **Model Comparison** charts ranking and DNF metrics alongside the tables and shows chronological tuning.
- **Dataset Explorer** shows distributions and relationships in the study data.
- **Model Insights** covers feature importance, ablations and learning curves.
- **Error Analysis** breaks down results by rain and retirements and shows classifier diagnostics.

Local predictions write to `logs/selected/YYYY_RNN.csv`. The dashboard never dispatches notifications.

### Dashboard setup on another Windows computer

Use a dedicated Python 3.12 environment. The dashboard uses a different PyArrow version from the study lockfile.

```powershell
py -3.12 -m venv .venv-dashboard
.\.venv-dashboard\Scripts\python.exe -m pip install -r requirements-dashboard.txt
.\.venv-dashboard\Scripts\python.exe test_dashboard.py
.\install-shortcut.ps1
```

The shortcut uses absolute paths. Reinstall it if the project moves. Startup diagnostics are in `logs/dashboard.log`. Leave the project environment in place.

### Optional command line and Tk interface

Run `python predict.py` for the older Tk selector or pass season and round directly.

For a fresh checkout, use Python 3.12 with Tk and install the study dependencies from the project root. The command-line mode works without Tk.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r study/requirements-lock.txt
.\.venv\Scripts\python.exe predict.py --list --season 2026
.\.venv\Scripts\python.exe predict.py --season 2026 --round 4
.\.venv\Scripts\python.exe -m unittest -v test_predict
```

The [race calendar](study/races.csv) starts in 2014. You can select every race after the opener through 2026 round 23. The first race has no training history. Treat predictions for very early races cautiously.

| Selected Grand Prix | Last race used in training | Training races |
|---|---|---:|
| 2025 R24 Abu Dhabi | 2025 R23 Qatar | 251 |
| 2026 R1 Australia | 2025 R24 Abu Dhabi | 252 |
| 2026 R2 China | 2026 R1 Australia | 253 |
| 2026 R4 Miami | 2026 R3 Japan | 255 |
| 2026 R23 Abu Dhabi | 2026 R22 Qatar | 274 |

The command line and Tk selector retain the original XGBoost regressor and DNF classifier. The selector reads outcomes strictly before the requested season and round, checks that the entire earlier calendar is present, and fits preprocessing on the eligible training rows only. Recent form uses up to five prior starts. All earlier races contribute training examples. Choosing an earlier race discards any later training history. The selected field includes all listed entrants, even those subsequently marked as non-starters. The starting grid and Q1 gap come from the published archive. Nonpositive grid slots are coded as 23. Weather comes from two UTC dates before the race. The model never uses its final classification, status, laps, pit stops or updated standings. It ranks only the selected field.

These are historical replays using archived entries, grids and weather observations. The 2026 extension in [season2026.parquet](study/season2026.parquet) uses Jolpica race data and Open-Meteo weather, supplemented with FastF1 history where available. Run `python study/season.py` after fetching the archive per the [source guide](study/SOURCES.md) to regenerate it. All selector data is included for offline use.


## Reproduce the academic results

Use the study environment created above. The prepared [merged data](study/merged.parquet), [expanded features](study/lab/features.parquet) and [driver predictions](study/lab/predictions.csv) are in the repository. No email credentials or API downloads are needed for the study.

```powershell
.\.venv\Scripts\python.exe -m study.check_features
.\.venv\Scripts\python.exe -m study.check_lab
```

To train the expanded models again, run `python -m study.lab` in the study environment and repeat the checks. This replaces the generated files under [study/lab](study/lab/). The [experiment guide](study/EXPERIMENTS.md) also covers reproduction of the original benchmark.

## Optional scheduled forecasts and email

The [GitHub Actions workflow](.github/workflows/f1_automation.yml) runs daily at 04:00 UTC or by manual trigger. It uses a separate [two-stage model](scripts/model_pipeline.py) that passes XGBoost retirement risk into XGBRanker. The dashboard selector does not change scheduled forecasts.

1. Once qualifying data is available, the [pipeline](scripts/run_pipeline.py) saves a forecast under `predictions/` and attempts a pre-race email.
2. After results arrive, it compares matching drivers against the stored forecast. Reports without a stored forecast are retrospective. Comparisons go under `comparisons/`.
3. The workflow commits updated data, forecasts, comparisons and [dispatch state](state.json). The state tracks previously sent rounds.

Configure `RESEND_API_KEY`, `NOTIFICATION_EMAIL` and optionally `SENDER_EMAIL` in GitHub Actions secrets. Use `python test_live.py` in the study environment for a mocked delivery test. Running the actual pipeline can send email and update state.

For a separate pipeline environment, install `python -m pip install -r requirements.txt`. Run `python scripts/run_pipeline.py --help` for all options. The script supports `--force-ingest`, `--skip-ingest --skip-engineer` and historical selections such as `--test-season 2026 --test-rounds 8 9 10`. The individual stages are [ingestion](scripts/ingestor.py), [feature engineering](scripts/engineer.py) and [training and evaluation](scripts/main.py). Local evaluation writes `logs/latest_test_results.csv` and `logs/actual_vs_predicted_ranks.png`.
