# Data provenance

- [FastF1](https://docs.fastf1.dev/) supplies the repository's data/raw/pro_f1_raw.parquet via scripts/ingestor.py. The study joins 2018–2025 race results and completed laps by season, round and driver abbreviation. Circuit location and prior distance completed enter the model. Same-race track temperature, rainfall and laps never enter it. Live qualifying remains in the scheduled pipeline.
- [Ergast archive via Rohan Rao](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020) supplies the 2014–2024 tables. [Jolpica F1](https://github.com/jolpica/jolpica-f1) supplies equivalent 2025 results, Q1 times, pit stops and driver standings. Together these add 79 races before FastF1 coverage and provide consistent results and qualifying fields. results.parquet is the normalized extract. For early races we use Ergast laps and circuit location.
- [Open-Meteo historical weather](https://open-meteo.com/en/docs/historical-weather-api) supplies ERA5 reanalysis from ECMWF via Open-Meteo, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). weather.csv contains daily mean temperature (°C), total precipitation (mm) and maximum 10 m wind speed (km/h) at each circuit two UTC dates before the race. These are historical proxies. Reanalysis may arrive later, so deployment needs timely observations. No race-day outcomes are weather inputs.

The weather join uses season and round after checking the observation date. merged.parquet includes raw fields for audit. Only the explicit study/evaluate.py feature list is valid for modeling. Leave these data credits with derived copies.

To regenerate from the repository root, run python study/download.py sport, python study/download.py and python study/build.py, in order. Network requests cache under cache/. API revisions can change results. The committed study snapshot supports offline evaluation.

## Expanded experiments

[enrich.py](enrich.py) uses the cached Ergast and Jolpica tables for prior-round championship points, sprint weekends and pit stops. New entrants start with zero points. Pit durations are filtered to 1–120 seconds before constructing team history. The study uses earlier results for driver and team form.

[climate.py](climate.py) uses [Open-Meteo historical weather](https://open-meteo.com/en/docs/historical-weather-api) (ERA5, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). It averages hourly relative humidity two UTC calendar days before each race. Reanalysis is a historical proxy and may have been published later. Race-day precipitation is excluded from predictors. The wet/dry evaluation uses observed FastF1 rain.

The prepared tables are included. To refresh them with the original source caches available, run `python -m study.enrich` and `python -m study.climate` from the repository root. The weather refresh downloads missing data. Then follow [the experiment instructions](EXPERIMENTS.md).
