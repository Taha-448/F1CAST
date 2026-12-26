# F1CAST walkthrough

**1**  Can machine learning beat the starting grid at predicting a Formula One race? We tested two questions. Where will each driver finish? And how likely are they to retire before the end? We compared nine approaches on two complete seasons.

**2**  We used Ergast and Jolpica to build one record per driver per race, including Q one times, pit stops and standings. Fast F one adds circuit locations and completed laps from twenty eighteen onward. We joined Open Meteo weather by circuit and date. To avoid using race day conditions, we used weather from two days earlier.

**3**  Here is the feature builder. The weather merge expects many drivers for one weather record. For each driver, shift moves the current result out of the rolling window. We average up to five earlier starts. We also aggregate teammates before shifting, so neither driver sees the other driver's result from the same race.

**4**  In evaluate dot py, the first ten seasons supply training data. The final two are held out. The encoder learns imputations and scaling on training rows, then transforms the test rows. The ranker receives the number of drivers in each race so it learns which drivers to compare. Results from earlier races update form, but model weights stay fixed.

**5**  Each race gets equal weight. Higher Spearman correlation means the predicted order tracks the result more closely. X G Boost scores point seven one three, compared with point seven zero four for the grid. Mean absolute error stays close to three positions for both. The grid actually recovers more podium drivers, about seventy two percent.

**6**  The bars show each race separately. Above zero, X G Boost does better. Below zero, the grid does better. Almost all of the average gain came in twenty twenty four. The grid had a slight edge the next season, so the evidence for a consistent improvement is weak.

**7**  One hundred of the nine hundred and forty five test entries were retirements. We chose each decision threshold on twenty twenty two and twenty twenty three. X G Boost leads on all three metrics, but its precision recall area is only point one five one. The random forest comes very close on F one score.

**8**  For overall order, we would choose X G Boost, while keeping the grid for podium predictions. For risk, use X G Boost to rank drivers cautiously. At the selected threshold it found eighty eight retirements but raised six hundred and sixty one false alarms. The live email system remains separate. Its archived forecasts let us check future performance against real results.