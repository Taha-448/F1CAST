# F1CAST video transcript

Muhammad Hassaan Nadeem (506382) and Muhammad Taha Anjum (511890)

The video shows the code running in VS Code and the local Streamlit dashboard. The captions below match the silent recording.

## 00:00  F1CAST

Can we predict the Formula 1 finishing order better than the starting grid? We also estimate each driver’s chance of failing to finish (DNF).

## 00:08  Race data

Ergast and Jolpica supply race results, qualifying times and standings. We match each driver to their race and count their pit stops.

## 00:17  Data merge

FastF1 adds circuit details and completed laps from 2018. We join on season, round and driver code. Ergast adds 79 earlier races.

## 00:25  Weather

Each driver in a race gets the same Open-Meteo weather record. We check that the observation date is two days before the race.

## 00:33  Recent form

We shift each driver’s results by one start before averaging the last five. A driver’s current finish can’t enter their own prediction.

## 00:41  37 inputs

Our 37 inputs include qualifying gaps, which can reveal speed hidden by grid penalties. We also include team reliability, circuit history and weather.

## 00:49  Two targets

The classifier learns who retired. The regressors predict either finishing position or the change from the grid, which we call Delta.

## 00:57  Validation

We try two settings per model across four validation years. For each year, we fit the model using only earlier seasons.

## 01:05  Study design

We train on 4,122 entries from 2014–2023. Every model faces the same test of 945 driver entries across 48 races in 2024 and 2025.

## 01:15  Delta scoring

We add the predicted change to the grid and sort the field. A driver starting eighth with a change of −2 gets a score of six.

## 01:24  Race replays

For a single race, we refit on every earlier Grand Prix in the archive. The filter excludes the selected race and everything after it.

## 01:32  Dashboard code

Changing the race or model runs predict(). Only after the forecast does score() compare it with the actual result.

## 01:40  VS Code test

The terminal checks saved predictions against the reported scores. It verifies 48 races, nine ranking methods and 14 classifier settings.

## 01:51  Run the app

We start Streamlit from the VS Code terminal. The dashboard runs locally and uses the project’s saved data.

## 02:00  Race Predictor

Choose a season, a Grand Prix and a ranking model. XGBoost Delta uses the same 37 inputs as direct XGBoost.

## 02:08  Japan 2026

Round 3 uses Australia and China from 2026, plus the earlier seasons. The predicted podium puts Antonelli first, ahead of Russell and Piastri.

## 02:16  Miami 2026

Switching to round 4 adds Japan’s results. The model now trains on 255 earlier races and picks Antonelli, Verstappen and Leclerc.

## 02:25  Driver results

The table ranks all 22 drivers. The bars show retirement risk from a separate XGBoost classifier that stays the same across ranking choices.

## 02:33  Miami replay

The average error was four places. We picked one of three podium drivers and got two finishing positions exactly right.

## 02:41  Reading errors

Each dot on the diagonal is an exact prediction. Gasly finished 13 places worse than predicted, while Pérez finished seven places better.

## 02:49  Full dataset

The merged study covers 5,067 driver entries in 252 races. The retirement rate varies by season, so we test on later years.

## 02:57  Model comparison

Back on the fixed 2024–2025 test, XGBoost Delta led on Spearman rank correlation at 0.7285. The starting grid scored 0.7036.

## 03:07  Position error

Lower is better. Delta missed by 2.9245 places on average, compared with 2.9617 for Random Forest Delta and 3.0159 for the grid.

## 03:16  Winner picks

The grid still picked 28 of 48 winners, compared with 25 for Delta. It also identified 71.5% of podium drivers, compared with 70.8% for Delta.

## 03:25  Retirement risk

We compared logistic regression, Random Forest, XGBoost and an MLP. Weighted XGBoost ranked risks best, with PR-AUC 0.1786 and ROC-AUC 0.6210.

## 03:35  False alarms

Unweighted XGBoost had the lowest Brier score (0.0958). At a threshold of 0.14, it caught 81 of 100 retirements but also flagged 558 finishers.

## 03:45  Thresholds

At 0.50 the model missed every retirement. The validation threshold raised F1 to 0.219, but only 12.7% of its alerts were correct.

## 03:53  Grid position

Shuffling the starting grid cut direct XGBoost’s rank correlation by 0.284. This helps explain why starting order is such a strong baseline.

## 04:01  Conclusion

We choose XGBoost Delta for the full order and the grid for winner picks. Unweighted XGBoost estimates risk best, but individual alerts are unreliable.
