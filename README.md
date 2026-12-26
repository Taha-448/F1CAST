# F1CAST: Formula 1 Race Ranking & DNF Predictor

## Open the Streamlit dashboard

Double-click **F1CAST** on the Windows desktop or run **F1CAST.cmd** in this folder. The launcher starts a local server on [127.0.0.1:8561](http://127.0.0.1:8561/f1cast/) and opens the default browser. Reopening it uses the same server. Closing the tab leaves the server available. In VS Code with the Python Debugger extension, select **F1CAST dashboard** and press F5.

Select a season, Grand Prix and ranking model. Changing any selection reruns the prediction using earlier races. **XGBoost Delta** is the dashboard default. It predicts finish minus grid, adds the change to each starting position and sorts the field.

Choose direct or Delta versions of XGBoost, Random Forest or Ridge, either ranker, Starting Grid or Original XGBoost. Race Analysis follows your selection. Displayed retirement probabilities use the original XGBoost classifier. Season Analysis uses saved Original XGBoost replays. Expanded models use settings selected from complete validation years before the chosen season or the first preset if none are available. The two-stage ranker has no historical risk input during the first two seasons.

**Predict race** repeats the fit. Use the sidebar to switch between seven views.

- **Race Predictor** shows podium picks, predicted order and DNF risk.
- **Race Analysis** compares the forecast with actual results after fitting. Inspect the scatter plot, signed errors, sortable classification and driver movement. Positive errors mean a worse finish than predicted.
- **Season Analysis** compares each race with the starting grid using correlation or mean absolute error. It uses [274 stored replays](study/replay.csv) generated with separate training cutoffs. Rebuild with `python replay.py` after changing the model or data.
- **Model Comparison** charts ranking and DNF metrics alongside the tables and shows chronological tuning.
- **Dataset Explorer** shows distributions and relationships in the study data.
- **Model Insights** covers feature importance, ablations and learning curves.
- **Error Analysis** breaks down results by rain and retirements and shows classifier diagnostics.

See the [expanded experiments](study/EXPERIMENTS.md) for the 37 inputs, chronological evaluation, results and reproduction commands. The comparison reports use 2024–2025 races. The interactive predictor keeps its separate race-by-race training cutoff.

Use the CSV buttons to save tables or hover over a Plotly chart and select the camera icon for a PNG. Local predictions also write to `logs/selected/YYYY_RNN.csv`. The dashboard never dispatches notifications.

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

The command line and Tk selector retain the original XGBoost regressor and DNF classifier. The selector reads outcomes strictly before the requested season and round, checks that the entire earlier calendar is present, and fits preprocessing on the eligible training rows only. Recent form uses up to five prior starts. All earlier races contribute training examples. Choosing an earlier race discards any later training history. The selected field includes all listed entrants, even those subsequently marked as non-starters. The starting grid and Q1 gap come from the published archive. Grid slots of zero or missing are placed at the back. Pre-race location and weather are available for the target. The model never uses its final classification, status, laps, pit stops or updated standings. It ranks only the selected field.

These are historical replays using archived entries, grids and weather observations. The study below remains a separate fixed-split comparison. Its performance numbers do not measure the refitted selector. The 2026 extension in [season2026.parquet](study/season2026.parquet) uses Jolpica race data and Open-Meteo weather, supplemented with FastF1 history where available. Run `python study/season.py` after fetching the archive per the [source guide](study/SOURCES.md) to regenerate it. All selector data is included for offline use.


## Original CS 245 benchmark and submission

[Slides](submission/F1CAST-slides.pdf) · [Video with code walkthrough](submission/F1CAST-walkthrough.mp4) · [Transcript](submission/transcript.md) · [Data sources](study/SOURCES.md) · [Merged dataset](study/merged.parquet)

**Question.** Once qualifying and grid information are available, how well can we order the drivers and estimate each driver's chance of retiring? The study compares five ways to rank the field and four binary classifiers. The daily email system below remains a separate two-stage predictor.

### Reproduce the study

In a Python 3.12 environment at the repository root, run the following commands. The frozen dataset is included. No API keys or network downloads are required after installation.

```sh
python -m pip install -r study/requirements-lock.txt
python study/evaluate.py
python study/verify.py
python test_live.py
```

The last command tests qualifying selection, feature engineering, training, preserved predictions and email formatting with mocked delivery. It writes test reports in a temporary directory. The [source guide](study/SOURCES.md) explains how to refresh the three inputs and rebuild the dataset. On Windows, install imageio-ffmpeg==0.8.2 and run `python submission/render.py` to rebuild the PDF and narrated MP4. That step uses Windows PowerShell, Microsoft Zira and Windows fonts. The numerical commentary describes this frozen run and needs review after any data change.

### Study design

We matched FastF1 race data to Ergast and Jolpica results by driver code, season and round. The historical tables add qualifying times, standings, pit stops and four earlier seasons. Open-Meteo adds local weather before each race. Of 5,105 records, we excluded 38 withdrawals, non-starts, illness cases, disqualifications and other administrative exclusions. The remaining 5,067 entries cover 252 races. The analysis is conditional on this eligible field. A live grid can differ.

We rank eligible drivers by recorded result order, including retirees. Finishers and lapped drivers are negatives for DNF. The remaining eligible statuses count as retirements. A missing or zero grid slot sorts behind the grid. Qualifying gap is the driver's Q1 time minus the fastest Q1 time, in seconds. The model uses earlier standings, five-start driver history, prior pit counts, distance completed and five-race team averages. Team results are aggregated before the time shift. Circuit identity and metadata provide track context. Weather is a historical proxy and may have publication delays.

Training covers **2014–2023** (4,122 entries, 204 races). Testing covers **2024–2025** (945 entries, 48 races). We fit medians, scaling and one-hot encoding only on training data. We hold model parameters fixed while earlier completed races update the history before each subsequent test race. No 2026 results enter the study. For each DNF model, 2014–2021 trains a preliminary model and 2022–2023 selects an F1-maximizing threshold. We then refit on all ten training seasons.

### Finishing order

| Approach | Spearman ↑ | MAE in places ↓ | NDCG ↑ | Podium overlap ↑ |
|---|---:|---:|---:|---:|
| Starting grid | 0.7036 | 3.0159 | 0.9604 | **71.5%** |
| Ridge regression | 0.7010 | 3.1453 | 0.9547 | 61.1% |
| Random forest regressor | 0.7042 | 3.0773 | 0.9569 | 67.4% |
| XGBoost regressor | **0.7131** | **3.0096** | **0.9606** | 68.8% |
| XGBRanker | 0.7102 | 3.0334 | 0.9597 | 69.4% |

We sort predictions within each race, breaking ties by driver ID. Each race contributes equally. Spearman measures agreement in order. MAE averages absolute rank errors. Full-field NDCG uses field size minus finish rank as relevance. Podium overlap is the fraction of the actual top three predicted in the top three.

**Choose XGBoost regression for overall order** and retain the grid for podium picks. XGBoost beats the grid on Spearman in 26 of 48 races. Its mean advantage is +0.0206 in 2024 and −0.0016 in 2025. That reversal and the small MAE change argue against assuming a consistent advantage.

### DNF classification

| Model | ROC-AUC ↑ | PR-AUC ↑ | F1 ↑ | Threshold |
|---|---:|---:|---:|---:|
| Logistic regression | 0.5512 | 0.1170 | 0.1996 | 0.08 |
| Random forest | 0.5696 | 0.1312 | 0.2069 | 0.17 |
| XGBoost | **0.6035** | **0.1509** | **0.2073** | 0.12 |
| Multilayer perceptron | 0.5159 | 0.1305 | 0.1651 | 0.13 |

These metrics pool the 945 held-out entries. PR-AUC uses trapezoidal integration. Average precision is separately available in [dnf.csv](study/dnf.csv). We prefer **XGBoost for relative risk**. It leads on precision-recall area in a field with 100 retirements (10.6%). At the selected threshold it flags 88 retirements and 661 finishers. That false-alarm rate makes automatic warnings unreliable. The scores do not establish probability calibration.

[Per-driver predictions](study/predictions.csv) · [Race-level metrics](study/by_race.csv) · [Ranking summary](study/ranking.csv) · [DNF summary](study/dnf.csv)

## Live forecasting and email


F1CAST is a machine learning pipeline designed to predict the final finishing positions of Formula 1 drivers and estimate their risk of DNF (Did Not Finish) during a race. It uses historical race data, track-specific metrics, and a two-stage modeling approach (classification + learning-to-rank).

---

## 📊 Pipeline Architecture

The pipeline consists of two stages implemented in **`xgboost`**:

1. **Stage 1 (DNF Classifier)**: An `XGBClassifier` predicts the binary probability that a driver will DNF due to mechanical failure, crashes, or track conditions.
2. **Stage 2 (Grid Ranker)**: An `XGBRanker` (optimizing for NDCG) takes the starting grid, team/driver rolling form, circuit metadata, and the **DNF probability** from Stage 1 to predict the final relative finishing positions of all drivers in a race.

```
                  ┌──────────────────────┐
                  │  Engineered Features  │
                  └──────────┬───────────┘
                             │
            ┌────────────────┴────────────────┐
            ▼                                 ▼
┌──────────────────────┐            ┌──────────────────┐
│  Stage 1: Classifier │            │  Stage 2: Ranker │
│   (Predicts DNF)     │            │   (XGBRanker)    │
└──────────┬───────────┘            └────────┬─────────┘
           │                                 ▲
           └─────────► DNF_Risk ─────────────┘
                       (Probability)
```

---

## 📂 Project Structure

```text
├── .github/workflows/         # GitHub Actions workflows
│   └── f1_automation.yml      # Serverless pipeline cron & manual trigger
├── data/                       # Dataset directories
│   ├── raw/                # Raw Parquet outputs (pro_f1_raw.parquet whitelisted)
│   └── engineered/         # Final engineered Parquet features
├── cache/                      # FastF1 download and sqlite caches (ignored by git)
├── predictions/                # Pre-race prediction grid JSON outputs
├── comparisons/                # Post-race prediction accuracy JSON outputs
├── logs/                       # Prediction csv exports and charts (ignored by git)
├── scripts/                    # Python pipeline scripts
│   ├── ingestor.py             # Fetches Ergast/FastF1 API data
│   ├── metadata.py             # Defines static circuit characteristics
│   ├── engineer.py             # Computes rolling forms & merges track metadata
│   ├── model_pipeline.py       # Two-stage XGBoost model implementation
│   ├── main.py                 # Splits data, trains model, and evaluates metrics
│   ├── state.py            # Idempotency and runner state manager
│   ├── notifier.py         # Formats and dispatches Resend HTML emails
│   └── run_pipeline.py     # Orchestrator running Stage 1-4
├── state.json                  # Tracks dispatched notification rounds
├── requirements.txt            # Python dependencies lists
├── .gitignore                  # Git ignore file (excludes caches/data/logs)
└── README.md                   # Project documentation
```

---

## ⚙️ Engineered Features

F1CAST uses a variety of engineered features to capture driver momentum, reliability, and track profile:
* **GridPosition**: The driver's starting grid slot.
* **DriverForm / TeamForm**: 5-race rolling average of finishing positions (shifted to prevent lookahead leakage).
* **Team_DNF_Rate**: 5-race rolling average of team DNF history.
* **Track Profile**: Circuit characteristics including tyre stress, asphalt abrasion, overtake difficulty, downforce configuration, brake severity, and altitude.
* **Era_Code**: Categorical split indicating the technical car regulation eras (e.g., 2014, 2017, 2022, 2026+).
* **SampleWeight**: Time-decay weight applied during training to prioritize recent race outcomes.

---
 
## 🤖 Serverless Automation (GitHub Actions)
 
F1CAST includes an automated serverless workflow running daily on **GitHub Actions** (`.github/workflows/f1_automation.yml`):
* **Trigger Schedule**: Runs daily at **`09:00 AM PKT`** (04:00 UTC).
* **Pre-Race Flow**: Automatically detects if Qualifying results are available for an upcoming GP. If a grid is found and has not been predicted yet:
  * Trains the model on all historical races, runs predictions for the upcoming race, writes `predictions/pred_*.json`, and sends a pre-race prediction email.
* **Post-Race Flow**: Checks for a recorded winner and completed laps. If the comparison has not been sent:
  * Compares the latest race against its saved forecast for matching drivers. Without a saved forecast, labels the report retrospective. Writes `comparisons/comp_*.json`, and sends a post-race results analysis email.
* **Auto-Commit**: Automatically pushes updated data files (`data/raw/pro_f1_raw.parquet`), state tracking (`state.json`), predictions, and comparisons back to your repository.
 
### 🔑 Repository Secrets Configuration
To enable email dispatches via Resend API:
1. Register on [Resend.com](https://resend.com) (free tier includes 3,000 emails/month).
2. Set the following secrets under **Settings** → **Secrets and variables** → **Actions**:
   * `RESEND_API_KEY`: Your Resend API Key (`re_...`).
   * `NOTIFICATION_EMAIL`: Recipient email address for notifications.
   * `SENDER_EMAIL`: *(Optional)* Custom verified sender email (defaults to `onboarding@resend.dev`).
 
---
 
## 🚀 Getting Started
 
### 1. Installation
Install the necessary python dependencies using requirements.txt:
```bash
pip install -r requirements.txt
```
 
### 2. Run Automated Pipeline (Single Command)
Runs ingestion, feature engineering, and model training/evaluation automatically in sequence:
```bash
python scripts/run_pipeline.py
```
 
#### Custom Pipeline Options:
```bash
# Ingest up to latest available races and evaluate on the single most recent race (trains on all prior races)
python scripts/run_pipeline.py
 
# Force re-downloading race data
python scripts/run_pipeline.py --force-ingest
 
# Skip ingestion & feature engineering if data is already prepared
python scripts/run_pipeline.py --skip-ingest --skip-engineer
 
# Explicitly test on specific season and rounds
python scripts/run_pipeline.py --test-season 2026 --test-rounds 8 9 10
```
 
### 3. Modular Step-by-Step Execution (Optional)
If you prefer running individual pipeline modules manually:
```bash
python scripts/ingestor.py     # Ingest raw FastF1 race data
python scripts/engineer.py     # Generate rolling form & track features
python scripts/main.py         # Train model & calculate predictions
```
 
---
 
## 📈 Evaluation Performance
 
Performance is evaluated using the **Spearman Rank Correlation Coefficient** (comparing predicted rank to actual finishing position).
 
Predictions for test sets are saved automatically in `logs/latest_test_results.csv` and visualization charts are saved to `logs/actual_vs_predicted_ranks.png`.
