# Expanded F1CAST experiments

How much can we improve on predicting that everyone finishes in starting order? We also estimate the probability that each driver will retire (DNF). Open **Model Comparison** for the scores, **Dataset Explorer** for the inputs, **Model Insights** for feature and training experiments, and **Error Analysis** for performance by race conditions.

## How to reproduce the results

From the repository root, use Python 3.12 with [the study dependencies](requirements-lock.txt). The prepared inputs are checked in. These commands require no downloads once dependencies are installed.

```powershell
python -m study.check_features
python -m study.lab
python -m study.check_lab
```

The second command refits the study models and regenerates [the report files](lab/). The final check compares ranking and classification scores with the saved driver predictions and checks experiment coverage. The dashboard loads those reports directly. Race Predictor defaults to XGBoost Delta and fits the chosen ranking model (except for the grid baseline) on earlier races each time you select an event, including earlier 2026 races for a 2026 selection. The scheduled email uses its existing pipeline.

## Evaluation design

- Train on 4,122 driver entries in 204 races from 2014 through 2023. Evaluate on 945 entries in 48 races from 2024 and 2025, including 100 retirements. Model weights stay fixed during evaluation. Historical features can update after each completed race.
- Compare two configurations per model across eight models. Validate on 2020, 2021, 2022 and 2023 in turn, fitting preprocessing and models on earlier seasons. Select by mean Spearman correlation for finishing order or average precision for DNF. Delta regressors reuse direct regression settings.
- Compare predicting finish directly with predicting finish minus grid and adding the grid position back. Rank the resulting scores within each race. For the two-stage ranker, generate DNF risk one year at a time using earlier seasons for 2016–2023. The first two seasons have missing risk. Refit the classifier on all training seasons for evaluation.
- Compare class weighting with ordinary training where supported. Compare a 0.50 threshold with one chosen for F1 on pooled forward predictions for 2022 and 2023. These years overlap model selection. Use the later test period to assess both choices.
- Inspect ROC and precision–recall curves, confusion counts and reliability plots. Brier score measures squared probability error. The plots diagnose calibration without changing the probabilities.
- Measure native tree importance and permutation importance over five shuffles per input. Compare seven cumulative feature groups and seven single-group removals with fixed XGBoost settings. These settings can differ from the tuned models. Learning curves change the fitting window ending in 2022 and keep 2023 for validation. Historical inputs retain available earlier results.

## Findings and limitations

| Method | Mean race Spearman ↑ | Mean absolute error in places ↓ | Winners correct |
| --- | ---: | ---: | ---: |
| Starting grid | 0.704 | 3.02 | 28/48 |
| Direct XGBoost | 0.713 | 3.02 | 22/48 |
| XGBoost delta | 0.729 | 2.92 | 25/48 |

XGBoost delta led on overall order and position error. The grid remained stronger for winners. Adding DNF risk to the ranker changed correlation by only 0.0002. Compare exact placements, positions within one or three places, podium and top-five overlap, and NDCG at ten before choosing a model for a particular goal.

Delta correlation fell from 0.742 in 37 dry races to 0.683 in 11 wet races. It was 0.682 in the ten races with at least four retirements and 0.741 in the remaining 38. These groups use observed outcomes for analysis only.

Weighting XGBoost improved DNF average precision from 0.159 to 0.182 but worsened Brier score from 0.096 to 0.213. The unweighted model at its selected 0.14 threshold caught 81 retirements with 558 false alarms. Treat risk estimates cautiously.

This is a retrospective benchmark. The original study already examined the same evaluation seasons. Small differences and small race subsets need confirmation on new seasons. Feature importance describes model behavior and cannot establish causation.
