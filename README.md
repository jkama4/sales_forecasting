# Sales Forecasting (AFCS 2026 final project)

Forecasts 28 days of daily unit sales for the 823 FOODS_3 items of Walmart store TX_3 (M5 subset).

The final forecast is the average of TSB x weekday profile and a dynamic regression on the store total (SNAP, events, Fourier terms, ARIMA errors) split over the items. It has a cross-validation RMSE of 2.744 against 2.782 for the best benchmark, and a test RMSE of 3.510 against 3.555.

## Folder structure

```
.vscode/       editor settings (Python interpreter, src/ on the import path)
data/          the course CSV files (not included, see below)
figures/       figures saved by the notebooks for the report and slides
notebooks/     analysis notebooks, run in order
  00_first_exploration.ipynb             first look at the data
  01_exploratory_analysis.ipynb          exploratory data analysis
  02_benchmarks.ipynb                    benchmark methods under time series cross-validation
  03_exponential_smoothing.ipynb         SES, ETS, Croston and TSB per item
  04_arima_and_dynamic_regression.ipynb  ARIMA per item, SARIMA and a regression with SNAP and events on the store total
  05_lightgbm.ipynb                      one LightGBM model for all items
  06_ensemble.ipynb                      combinations of the best models and a table of all models
  07_final_forecast.ipynb                final forecast, test score and submission file
  08_stock_levels_and_sales_jump.ipynb   90% stock levels per item and why the forecasts are too low
reference/     background material
results/       cross-validation and test tables written by the notebooks
src/           shared code
  constants.py   data paths, forecast horizon and cross-validation origins
  features.py    FeatureTable (sales, calendar and prices in one long table)
  utils.py       data helpers, weekday profile, Croston and TSB
  models.py      the methods used by notebooks 06 and 07
submission/    forecast_submission.csv, the final forecast in the sample submission format
```

## Data

The data files are not included. Put these course files in `data/` with exactly these names:

- `calendar_afcs2026.csv`
- `sell_prices_afcs2026.csv`
- `sales_train_validation_afcs2026.csv`
- `sales_test_validation_afcs2026.csv` (if your copy is called `..._afcs2025.csv`, rename it)
- `sales_test_evaluation_afcs_2026.csv` (used only after the final forecast is made: notebook 07 scores it and notebook 08 analyses it)
- `sample_submission_afcs2026.csv`

## How to run

Use Python 3.12 or newer (the results were made with Python 3.14).

```
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Open the notebooks in `notebooks/` and run them in order from top to bottom. Each notebook adds `../src` to the import path and writes its tables to `results/` and its figures to `figures/`. Later notebooks read the result tables of earlier ones, so keep the order.

Run times on a laptop: notebook 04 takes about 5 to 10 minutes (ARIMA per item), notebook 03 about 1 to 3 minutes, all others under a minute.

To run everything from the command line:

```
cd notebooks
for nb in 0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$nb"; done
```

## Results

| Model | CV RMSE | Test RMSE |
|---|---|---|
| Ensemble: TSB x weekday + regression with SNAP (submitted) | 2.744 | 3.510 |
| TSB x weekday | 2.752 | 3.490 |
| SARIMA store total, split over items | 2.771 | 3.579 |
| Regression with SNAP, split over items | 2.776 | 3.582 |
| Best benchmark: mean of last 28 days x weekday | 2.782 | 3.555 |
| LightGBM | 3.031 | |

Cross-validation uses four 28-day windows with origins d_1829, d_1857, d_1885 and d_1913. The test period is d_1942 to d_1969 (23 May to 19 June 2016). Full tables are in `results/`.
