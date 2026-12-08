# Delhi AQI Prediction

A Random Forest pipeline that **forecasts Delhi's Air Quality Index (AQI) one hour ahead** from two years of hourly pollutant readings (CO, NO, NO₂, SO₂, O₃, PM2.5, PM10, NH₃), paired with a static, data-driven dashboard that walks through the cleaning, feature engineering, and model results.

![Dashboard overview](images/dashboard_hero.png)


## What's in here

| File | Purpose |
|---|---|
| `main_changes.py` | **The pipeline to run.** Final, corrected version — see [Pipeline versions](#pipeline-versions) below. |
| `main.py`, `main_new.py` | Earlier iterations of the pipeline, kept for reference. |
| `delhi_aqi.csv` | Raw hourly pollutant readings. |
| `delhi_aqi_final.csv` | Output after anomaly fixing / cleaning. |
| `delhi_aqi_feature_engineered.csv` | Output after feature engineering, ready for model training. |
| `index.html` | Static dashboard presenting the pipeline stages, data patterns, and model performance. |
| `images/` | Model charts and dashboard screenshots used in this README. |
| `data.js` | Precomputed stats (row counts, MAE, R², hourly/monthly AQI patterns, feature importances) consumed by `index.html`. The model results in it are rewritten every time `main_changes.py` runs. |

## Pipeline versions

There are three copies of the pipeline in the repo, representing its evolution. **`main_changes.py` is the one to use** - it fixes three bugs present in the earlier versions:

1. **Sensor freeze detection undercounted run lengths.** The earlier `value == shift(1)` check never flags the first value in a frozen run, so it was never replaced. `main_changes.py` groups consecutive equal values directly, capturing the full run.
2. **Rolling-window features leaked the current hour.** Pandas' `.rolling()` is trailing-inclusive by default, so `pm2_5_rolling3` / `pm10_rolling3` etc. included the very row the AQI target was computed from. Fixed by shifting one step before rolling, so windows only look at strictly past hours.
3. **AQI was computed from scaled/engineered values instead of raw µg/m³ readings.** The CPCB sub-index formulas (e.g. `x <= 30`, `x <= 60`) assume real-world units, so raw `pm2_5`/`pm10` are preserved separately and used for the AQI target.

The pipeline also uses a **chronological train/test split** (`shuffle=False`) rather than a random split, since lag and rolling features make neighboring hours look artificially similar — a random split would leak information from the test set into training.

## Pipeline stages (`main_changes.py`)

1. **Load & sanity checks** — missing values, duplicate timestamps, negative readings.
2. **Time-gap filling** — reindexes to a continuous hourly range and interpolates.
3. **Outlier capping** — IQR-based capping, then a wider 2.5× IQR ceiling pass.
4. **Sensor freeze correction** — replaces runs of ≥5 identical consecutive values (stuck sensors) with interpolated values, run on `no` and `o3`.
5. **Nighttime O₃ correction** — ozone should fall after dark (it forms from sunlight); implausibly high overnight O₃ readings are interpolated and hard-capped.
6. **Plateau smoothing** — smooths interior points of flat runs sitting at the outlier ceiling.
7. **Feature engineering** — calendar features (hour, month, day of week, season, weekend flag), cyclical sin/cos encodings, and lag (1h, 24h) + rolling (3h, 24h) pollutant features.
8. **AQI construction** — computed from raw PM2.5/PM10 sub-index formulas (CPCB methodology), taking the max of the two sub-indices.
9. **Forecast target** — the model predicts the AQI `FORECAST_HORIZON` hours later (default: 1 hour). Inputs are only what is known at the current hour: every pollutant reading, the current AQI, and lag/rolling history.
10. **Model training** — `RandomForestRegressor` (100 trees) on a chronological 80/20 split, evaluated with MAE and R² and compared with a "no change" baseline (AQI in an hour = AQI now).
11. **Dashboard update** — writes the model results into `data.js` for `index.html`.

Running the script also produces `feature_importance.png` (top 15 features) and `actual_vs_predicted.png` (scatter of predicted vs. actual AQI on the held-out set).

## Results

The model forecasts the AQI **one hour ahead**, and is tested on the most recent 20% of hours, which it never saw during training.

| Metric | Value |
|---|---|
| R² (held-out future hours) | 0.972 |
| MAE | 20.63 AQI points |
| "No change" baseline MAE | 34.79 AQI points |
| Improvement over baseline | 41% smaller error |
| Rows used | 18,968 (after gap-filling) |
| Train / test split | 15,154 / 3,789 hours |

The "no change" baseline simply assumes the AQI an hour from now equals the AQI now. Beating it is the real test of a short-term forecast: the R² looks high for both, because Delhi's AQI changes gradually from hour to hour.

The most important input is `aqi_now` (the current AQI), followed by the current PM2.5 and PM10 readings and the time of day (`hour_sin`). The model adds most of its value by learning how the AQI tends to move next, for example the daily rise and fall shown in the dashboard.

### Longer horizons

Change `FORECAST_HORIZON` at the top of `main_changes.py` to forecast further ahead:

| Horizon | Model MAE / R² | "No change" MAE / R² | Improvement |
|---|---|---|---|
| 1 hour | 20.63 / 0.972 | 34.79 / 0.913 | 41% |
| 6 hours | 85.45 / 0.685 | 127.19 / 0.235 | 33% |
| 24 hours | 116.94 / 0.447 | 121.06 / 0.287 | 3% |

Accuracy drops quickly beyond a few hours. Next-day forecasts would need weather inputs (wind, temperature, humidity, rain), which this dataset does not include.

### Model charts

| 1-hour-ahead forecast vs. actual AQI (held-out hours) | Top 15 feature importances |
|---|---|
| ![Actual vs predicted AQI](images/actual_vs_predicted.png) | ![Feature importance](images/feature_importance.png) |

## Dashboard screenshots

Open `index.html` to explore these interactively.

**Pipeline stages**

![Pipeline stages](images/dashboard_pipeline.png)

**Cleaning summary**

![Cleaning summary](images/dashboard_cleaning.png)

**Daily and seasonal AQI patterns**

![AQI patterns](images/dashboard_patterns.png)

**Model performance**

![Model performance](images/dashboard_model.png)

## Running it locally

```bash
pip install pandas numpy scikit-learn matplotlib
python main_changes.py
```

This reads `delhi_aqi.csv`, runs the full pipeline, prints diagnostics for each cleaning step to the console, and writes `delhi_aqi_final.csv`, `delhi_aqi_feature_engineered.csv`, `feature_importance.png` and `actual_vs_predicted.png`, and updates the model results in `data.js`. Copy the two charts into `images/` to refresh the README.

To view the dashboard, just open `index.html` in a browser — it reads its numbers from `data.js`, so no server is required.

## Data

Hourly pollutant data (CO, NO, NO₂, SO₂, O₃, PM2.5, PM10, NH₃) from Delhi monitoring stations, spanning November 2020 to January 2023 (~18.8K raw hourly rows before gap-filling).
