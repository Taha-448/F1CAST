# Data provenance

- [FastF1](https://docs.fastf1.dev/) supplies the repository's data/raw/pro_f1_raw.parquet via scripts/ingestor.py. The study joins 2018–2025 race results and completed laps by season, round and driver abbreviation. Circuit location and prior distance completed enter the model. Same-race track temperature, rainfall and laps never enter it. Live qualifying remains in the scheduled pipeline.
- [Ergast archive via Rohan Rao](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020) supplies the 2014–2024 tables. [Jolpica F1](https://github.com/jolpica/jolpica-f1) supplies equivalent 2025 results, Q1 times, pit stops and driver standings. Together these add 79 races before FastF1 coverage and provide consistent results and qualifying fields. results.parquet is the normalized extract. For early races we use Ergast laps and circuit location.
- [Open-Meteo historical weather](https://open-meteo.com/en/docs/historical-weather-api) supplies ERA5 reanalysis from ECMWF via Open-Meteo, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). weather.csv contains daily mean temperature (°C), total precipitation (mm) and maximum 10 m wind speed (km/h) at each circuit two UTC dates before the race. These are historical proxies. Reanalysis may arrive later, so deployment needs timely observations. No race-day outcomes are weather inputs.

The weather join uses season and round after checking the observation date. merged.parquet includes raw fields for audit. Only the explicit study/evaluate.py feature list is valid for modeling. Leave these data credits with derived copies.

To regenerate from the repository root, run python study/download.py sport, python study/download.py and python study/build.py, in order. Network requests cache under cache/. API revisions can change results. The committed study snapshot supports offline evaluation.

