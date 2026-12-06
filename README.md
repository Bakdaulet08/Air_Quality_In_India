# Air Quality in India: PM2.5 Analysis (2015–2020)

Exploratory analysis and time-series feature engineering on daily air-quality data for Indian cities.
Goal: understand how PM2.5 differs by **city** and **season**, find anomalies, check the effect of the
COVID-19 lockdown, and prepare features for a future PM2.5 prediction model.

**Data:** [Air Quality Data in India (Kaggle)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india/data), file `city_day.csv`
**Stack:** Python, pandas, NumPy, matplotlib, statsmodels / scikit-learn (imports for the modelling stage)

## Repository structure

| File | Description |
|---|---|
| `analysis.ipynb` | Full analysis notebook |
| `generate_charts.py` | Script that reproduces all PNG charts |
| `charts/` | 14 PNG charts used in this report |
| `city_day.csv` | Raw dataset |

Reproduce charts: `pip install pandas numpy matplotlib && python generate_charts.py`

## 1. Data preparation

- Raw data: **29,531 rows × 16 columns** (city, date, 12 pollutants, AQI, AQI bucket).
- Many pollutant values are missing, so rows with any NaN were dropped: **6,236 rows** remain (about 21%).
  No duplicates; `Date` converted to datetime.
- Remaining coverage is uneven: Hyderabad (1,618 rows), Delhi (1,224), Visakhapatnam (1,131) … Gurugram (119).
- Seasons: Winter (Dec–Feb), Summer (Mar–May), Monsoon (Jun–Aug), Post-monsoon (Sep–Nov).

![Missing values](charts/01_missing_values.png)
![Rows per city](charts/02_rows_per_city.png)

## 2. Aggregation and group analysis

**AQI categories.** Most days are *Moderate* (2,521) or *Satisfactory* (2,079); 124 days are *Severe*.

![AQI buckets](charts/03_aqi_bucket_distribution.png)

**City × season.** Delhi in winter is the worst group (mean PM2.5 ≈ 173 µg/m³), followed by Delhi post-monsoon (≈ 143)
and Patna in winter (≈ 113). The cleanest groups are Amaravati (≈ 16) and Hyderabad (≈ 17) in the monsoon.

![Heatmap](charts/04_pm25_city_season_heatmap.png)

**Winter vs monsoon.** Winter PM2.5 is higher than monsoon in every city with data for both seasons,
from ×1.8 (Amritsar) to ×5.0 (Patna).

![Winter/monsoon ratio](charts/05_winter_vs_monsoon_ratio.png)

**Poor-air days (AQI > 200).**

![Poor days](charts/06_poor_days_share.png)

**Season mix.** In winter about 33% of days are Poor or worse (16.9% Poor + 12.3% Very Poor + 3.4% Severe);
in the monsoon only about 2.8%.

![Season mix](charts/08_season_aqi_mix.png)

**PM2.5 vs AQI.** Mean PM2.5 rises steadily with the AQI category, from ≈ 15 (Good) to ≈ 289 µg/m³ (Severe).

![PM2.5 by bucket](charts/07_pm25_by_aqi_bucket.png)

**Skewed distributions.** In some groups the mean is well above the median (largest gap: Delhi post-monsoon,
143 vs 122), which means a few extreme days pull the average up.

![Distribution](charts/09_pm25_distribution_by_city.png)

## 3. Anomalies and COVID-19 lockdown

Anomaly = day with |z-score| > 3 within its city-season group. Share of anomalous days is low everywhere (up to about 1.4% in Amritsar).

![Anomalies](charts/10_anomalies_by_city.png)

**Lockdown (Apr–Jun 2020 vs Apr–Jun 2019).** Only 6 cities have data for both periods. All six show lower PM2.5
in 2020, between −24% (Hyderabad) and −46% (Visakhapatnam); Delhi dropped by about 38% (79 → 49 µg/m³).

![Lockdown](charts/11_lockdown_change.png)

## 4. Time series (Hyderabad, the best-covered city)

1,618 observed days out of 1,759 in the range. Weekly and monthly means smooth the noise; 12 days are flagged as unusual (z > 3),
the largest being about 525 µg/m³ in February 2016.

![Time series](charts/12_timeseries_overview.png)

**Trend and seasonality.** Mean PM2.5 decreases from 2015 (≈ 78) to 2020 (≈ 35), but 2015 and 2020 are partial years.
There is a clear seasonal cycle: peak in Dec–Jan (≈ 64–68), minimum in Jul–Aug (≈ 16–17).

![Trend and seasonality](charts/13_trend_and_seasonality.png)

**Rolling indicators.** The 7-day EWM (correlation with daily values 0.84) follows the data more closely than
the 7-day rolling mean (0.73); the expanding mean (0.35) reacts slowly and shows the long-run level.

![Rolling](charts/14_rolling_indicators.png)

## 5. Feature engineering (for modelling)

Built per city without row loss: lags `PM2.5_lag1`, `PM2.5_lag7`; rolling `mean/std` over 7 days and `mean` over 30 days
(window excludes the current day, `closed="left"`, to avoid leakage); lag-1 vs lag-7 change; `dayofweek`, `is_weekend`;
cyclic `month_sin` / `month_cos`. The feature matrix combines gas pollutants (NO, NO2, NOx, CO, SO2, O3),
time features and City/Season dummies.

## Findings and implications

1. **City matters.** Pollution levels differ strongly between cities, so `City` should be a model feature.
2. **Seasonality is strong.** Winter is much worse than monsoon, so season/month features are needed.
3. **Extreme days.** Means hide rare spikes, so also track the count of high-pollution days, not only averages.
4. **Lockdown effect.** PM2.5 fell in all 6 comparable cities, consistent with lower traffic and industrial activity,
   but weather could also contribute.
5. **PM2.5 is a good target.** It tracks AQI categories closely.

## Limitations

- Dropping all NaN rows keeps only ~21% of the data and leaves some city-season groups empty (e.g. Gurugram has no winter data, Patna no post-monsoon).
- The lockdown comparison covers only 6 cities and does not control for weather.
- Trend by year is affected by partial coverage in 2015 and 2020.
- The notebook stops at feature preparation; a predictive model (linear regression / random forest) is the next step.
