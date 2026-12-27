# F1CAST experimental results

**XGBoost Delta is our choice for finishing order.** Compared with predicting the starting grid, it reduced mean absolute error by 0.0914 places per driver. The advantage depends on the question. For predicting just the winner, the grid was more accurate.

**For DNF probabilities, we prefer unweighted XGBoost.** Weighted XGBoost separated retirements from finishers better, but its probability errors were larger. Both models generated too many false alarms for reliable retirement warnings.

## What we tested

Each row represents one eligible driver in a Grand Prix. The [merged dataset](merged.parquet) combines three [public data sources](SOURCES.md). Ergast and Jolpica supply results, Q1 times, standings and pit stops from 2014. FastF1 adds circuit information and lap counts from 2018. Open-Meteo adds historical weather. The [expanded feature table](lab/features.parquet) has 37 predictors covering grid, history, qualifying, standings, pit stops, circuits and weather.

| Period | Races | Driver entries | Use |
| --- | ---: | ---: | --- |
| 2014–2023 | 204 | 4,122 | Training and chronological validation |
| 2024–2025 | 48 | 945 | Common test period for both tasks |

We remove non-starters, withdrawals and administrative exclusions before evaluating either task. Retirements keep their recorded position among eligible drivers. A DNF is a remaining result outside the finished or lapped status categories. Of the test entries, 100 retired (10.6%).

All scores below come from **Model Comparison → Expanded study**. Model parameters stay fixed through the test period. Recent form and other historical inputs update after each completed race. The dashboard's individual race predictions refit models up to each selected event, so their results can differ. The 2026 archive is available for those replays only.

## Finishing order

| Method | Spearman ↑ | MAE in places ↓ | NDCG ↑ | Podium overlap ↑ | Winners correct ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost Delta | 0.7285 | 2.9245 | 0.9618 | 70.8% | 25/48 |
| Random Forest Delta | 0.7220 | 2.9617 | 0.9607 | 70.1% | 26/48 |
| Random Forest | 0.7193 | 3.0054 | 0.9592 | 70.1% | 21/48 |
| Ridge Delta | 0.7153 | 3.0289 | 0.9606 | 69.4% | 24/48 |
| Two-stage Ranker | 0.7138 | 3.0152 | 0.9599 | 68.8% | 26/48 |
| XGBRanker | 0.7135 | 3.0109 | 0.9597 | 68.8% | 27/48 |
| XGBoost | 0.7135 | 3.0181 | 0.9587 | 68.1% | 22/48 |
| Ridge | 0.7085 | 3.0669 | 0.9591 | 68.1% | 24/48 |
| Starting grid | 0.7036 | 3.0159 | 0.9604 | 71.5% | 28/48 |

Every race has equal weight. Spearman measures agreement across the full order. MAE averages absolute rank errors. NDCG gives greater weight to the front of the field using field size minus finishing rank as relevance. Podium overlap counts how many of the actual top three appear in the predicted top three, regardless of order.

Delta models predict **finish minus starting position**, add that change back to the grid and sort the drivers. For example, a predicted change of −2 from eighth gives a score of six before sorting. Direct regressors predict finishing position itself. The rankers learn order within each race.

XGBoost Delta beat the grid on Spearman in **27 of 48 races**. It averaged 0.7696 against 0.7381 in 2024 and 0.6875 against 0.6692 in 2025. The grid picked 28 winners to Delta's 25. The grid also had the highest podium overlap at 71.5%, followed by XGBoost Delta at 70.8%. Adding retirement risk to XGBRanker increased mean Spearman by only 0.0002.

[All ranking metrics](lab/position.csv) · [Scores by race](lab/by_race.csv) · [Driver predictions](lab/predictions.csv)

## DNF risk

| Classifier | ROC-AUC ↑ | PR-AUC ↑ | F1 ↑ | Threshold | Brier ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost (weighted) | 0.6210 | 0.1786 | 0.2188 | 0.38 | 0.2131 |
| XGBoost | 0.6198 | 0.1534 | 0.2192 | 0.14 | 0.0958 |
| Random Forest | 0.5851 | 0.1532 | 0.2166 | 0.14 | 0.0971 |
| Random Forest (weighted) | 0.5966 | 0.1392 | 0.2171 | 0.38 | 0.2091 |
| Logistic regression | 0.5807 | 0.1392 | 0.2067 | 0.11 | 0.0972 |
| Logistic regression (weighted) | 0.5698 | 0.1254 | 0.2013 | 0.33 | 0.2222 |
| MLP | 0.5172 | 0.1060 | 0.1994 | 0.04 | 0.1429 |

These metrics pool all 945 test entries. ROC-AUC and PR-AUC summarize how well each classifier separates the two groups across thresholds. PR-AUC uses trapezoidal integration. Average precision (AP), used for tuning, is reported separately. F1 balances precision and recall at the validation threshold. Brier score measures mean squared probability error.

- **Probability estimates.** Unweighted XGBoost had the lowest Brier score. Its 0.14 threshold caught 81 of 100 retirements and flagged 558 finishers. Only 12.7% of its alerts were correct. At 0.50 it predicted no retirements.
- **Relative risk.** Weighted XGBoost had the best ROC-AUC and PR-AUC. At 0.38 it caught 91 retirements but flagged 641 finishers. Weighting improved separation at the cost of much larger probability errors.

[Both threshold settings and confusion counts](lab/classification.csv) · [Validation scores](lab/tuning.csv)

## Where the models struggle

- **Race conditions.** XGBoost Delta averaged 0.683 Spearman in 11 wet races and 0.742 in 37 dry races. It averaged 0.682 in the ten races with at least four retirements and 0.741 in the other 38. We used observed rain and retirement counts only to [group races after prediction](lab/slices.csv).
- **Feature selection.** In the [fixed-configuration ablation](lab/ablation.csv), direct XGBoost scored 0.705 with all inputs, 0.635 without grid position and 0.718 without the history group. Adding features did not consistently improve performance. [Importance scores](lab/importance.csv) describe model behavior and cannot establish causation.
- **Generalization.** The original benchmark already examined these test seasons. The expanded analysis is retrospective. Small differences and results from small subsets need confirmation on new races. Archived weather is a historical proxy and may have been published after the prediction time.

## Evaluation design

- Train on 4,122 driver entries in 204 races from 2014 through 2023. Evaluate on 945 entries in 48 races from 2024 and 2025, including 100 retirements. Model weights stay fixed during evaluation. Historical features can update after each completed race.
- Compare two configurations per model across eight models. Validate on 2020, 2021, 2022 and 2023 in turn, fitting preprocessing and models on earlier seasons. Select by mean Spearman correlation for finishing order or average precision for DNF. Delta regressors reuse direct regression settings.
- Compare predicting finish directly with predicting finish minus grid and adding the grid position back. Rank the resulting scores within each race. For the two-stage ranker, generate DNF risk one year at a time using earlier seasons for 2016–2023. The first two seasons have missing risk. Refit the classifier on all training seasons for evaluation.
- Compare class weighting with ordinary training where supported. Compare a 0.50 threshold with one chosen for F1 on pooled forward predictions for 2022 and 2023. These years overlap model selection. Use the later test period to assess both choices.
- Inspect ROC and precision–recall curves, confusion counts and reliability plots. Brier score measures squared probability error. The plots diagnose calibration without changing the probabilities.
- Measure native tree importance and permutation importance over five shuffles per input. Compare seven cumulative feature groups and seven single-group removals with fixed XGBoost settings. These settings can differ from the tuned models. Learning curves change the fitting window ending in 2022 and keep 2023 for validation. Historical inputs retain available earlier results.

## Reproduce the study

Run these commands from the repository root with Python 3.12 in a dedicated environment. After installation, the committed inputs support offline evaluation.

```powershell
python -m pip install -r study/requirements-lock.txt
python -m study.check_features
python -m study.check_lab
```

The checks validate the input history and compare key scores with saved predictions. To refit the expanded models and overwrite the [generated reports](lab/), run the following commands. The Markdown tables summarize the current snapshot and need review if the data or models change.

```powershell
python -m study.lab
python -m study.check_lab
```

See [learning curves](lab/learning.csv), [input coverage](lab/coverage.csv) and the [feature definitions](enrich.py) for additional diagnostics.

### Original benchmark

The earlier 20-input comparison used the same split with different model settings. Its [ranking table](ranking.csv), [DNF table](dnf.csv), [predictions](predictions.csv) and [race metrics](by_race.csv) remain available under **Original benchmark**. Rebuild with `python study/evaluate.py` and check with `python study/verify.py`. Differences between the two studies cannot be attributed solely to the extra features.
