# Sales Forecasting (AFCS 2026 final project)

Forecasting 28 days of daily unit sales for the 823 FOODS_3 items of Walmart store TX_3 (M5 subset).

## Folder structure

```
.vscode/       editor settings (Python interpreter, src/ on the import path)
data/          the course CSV files (not in git, see below)
figures/       figures saved by the notebooks for the report and slides
notebooks/     analysis notebooks, run in order
  00_first_exploration.ipynb          first look at the data
  01_exploratory_analysis.ipynb       EDA for the report (Akira)
  02_benchmarks.ipynb                 benchmark methods under time series cross-validation
  03_exponential_smoothing.ipynb      SES, ETS, Croston and TSB per item
  04_arima_and_dynamic_regression.ipynb  ARIMA per item, SARIMA and a regression with SNAP and events on the store total
  05_lightgbm.ipynb                   one LightGBM model for all items
  06_ensemble.ipynb                   combinations of the best models and a table of all models
  07_final_forecast.ipynb             final forecast, test score and submission file
reference/     background material
results/       tables and CV results written by the notebooks
src/           shared code: constants.py (data paths), features.py (FeatureTable), utils.py, models.py (methods for 06 and 07)
submission/    final forecast file
```

## Data

The `data/` folder is kept out of git. Download these files from Canvas and put them in `data/`:

- `calendar_afcs2026.csv`
- `sell_prices_afcs2026.csv`
- `sales_train_validation_afcs2026.csv`
- `sales_test_validation_afcs2026.csv`
- `sales_test_evaluation_afcs_2026.csv` (only for the final score, never for training)
- `sample_submission_afcs2026.csv`

## Setup

Use Python 3.12.

```
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Open a notebook in `notebooks/` and run it top to bottom. Each notebook adds `../src` to the import path, so `import constants` and `from features import FeatureTable` work.

## Useful Functions/Methods (Cheat Sheet)
Since we're using Python rather than R, I let Claude make a quick overview of all functions 
we've used in R, but the Pythonic versions (so we don't need to endlessly scroll through docs
or search the internet for the right functions).
 
Written from memory; check signatures against each library's docs before relying on them.
 
| Task (R / fpp3) | statsmodels | sktime | darts |
|---|---|---|---|
| **Plot series** (`autoplot`) | n/a (use matplotlib) | `utils.plotting.plot_series` | `TimeSeries.plot()` |
| **ACF / PACF** (`ACF`, `PACF`) | `graphics.tsaplots.plot_acf`, `plot_pacf` | `utils.plotting.plot_correlations` | `utils.statistics.plot_acf`, `plot_pacf` |
| **Lag plots** (`gg_lag`) | `graphics.tsaplots.lag_plot` | `utils.plotting.plot_lags` | n/a |
| **Seasonal plots** (`gg_season`, `gg_subseries`) | n/a (pivot by weekday or month and plot) | n/a | n/a |
| **STL decomposition** (`STL`) | `tsa.seasonal.STL(...).fit().plot()` | `transformations.series.detrend.Deseasonalizer` | `utils.statistics.extract_trend_and_seasonality` |
| **Box-Cox** (`box_cox`, `guerrero`) | `scipy.stats.boxcox` (needs positive data) | `transformations.series.boxcox.BoxCoxTransformer` | `dataprocessing.transformers.BoxCox` |
| **KPSS** (`unitroot_kpss`) | `tsa.stattools.kpss` | n/a | `utils.statistics.stationarity_test_kpss` |
| **Differencing** (`difference`) | n/a (use pandas `.diff(1)` or `.diff(7)`) | `transformations.series.difference.Differencer` | `dataprocessing.transformers.Diff` |
| **Seasonality check** | n/a | n/a | `utils.statistics.check_seasonality` |
| **Naive / seasonal naive / mean / drift** (`NAIVE`, `SNAIVE`, `MEAN`, `RW(drift)`) | n/a | `forecasting.naive.NaiveForecaster(strategy="last" / "mean" / "drift", sp=7)` | `NaiveMean`, `NaiveSeasonal(K=7)`, `NaiveDrift` |
| **ETS** (`ETS`) | `tsa.exponential_smoothing.ets.ETSModel` | `forecasting.ets.AutoETS` | `ExponentialSmoothing`, `StatsForecastETS` |
| **ARIMA / SARIMA** (`ARIMA`) | `tsa.arima.model.ARIMA`, `tsa.statespace.sarimax.SARIMAX` | `forecasting.arima.AutoARIMA` | `ARIMA`, `AutoARIMA` |
| **Dynamic regression** (`ARIMA(y ~ x)`) | `SARIMAX(endog, exog=...)` | `AutoARIMA` accepts `X` | `ARIMA` with `future_covariates` |
| **Fourier terms** (`fourier(K=)`) | `tsa.deterministic.DeterministicProcess` + `Fourier` | `transformations.series.fourier.FourierFeatures` | `utils.timeseries_generation.datetime_attribute_timeseries` (cyclic encoding) |
| **VAR** (`VAR`) | `tsa.api.VAR` | n/a | n/a |
| **Prophet** (`prophet`) | n/a | `forecasting.fbprophet.Prophet` | `Prophet` |
| **Global ML model** (beyond the course) | n/a | `forecasting.compose.make_reduction` | `LightGBMModel`, `LinearRegressionModel` (with `lags` and `future_covariates`) |
| **Residual diagnostics** (`gg_tsresiduals`) | `ARIMAResults.plot_diagnostics()` | n/a | `utils.statistics.plot_residuals_analysis` |
| **Ljung-Box** (`ljung_box`) | `stats.diagnostic.acorr_ljungbox` | n/a | n/a |
| **Time-series CV** (`stretch_tsibble`) | n/a | `ExpandingWindowSplitter`, `forecasting.model_evaluation.evaluate` | `model.historical_forecasts(...)` |
| **Accuracy** (`accuracy()`: RMSE, MAE, MASE) | `tools.eval_measures.rmse` | `performance_metrics.forecasting.MeanSquaredError(square_root=True)`, `mean_absolute_scaled_error` | `darts.metrics.rmse`, `mae`, `mase` |
 
## Practical notes for this project
 
- **Per-item local models.** `statsmodels` is the most transparent, but you loop over items yourself and there is no auto-selection (no `AutoETS` or `AutoARIMA` equivalent). Use `statsforecast` to fit many series quickly.
- **Global model and CV.** `darts` and `sktime` make the most sense for the global ML model and for time-series CV with covariates.
- **Cross-validation.** Do the CV in one library consistently, and don't mix splits across libraries.
- **Decomposition and diagnostics.** The `statsmodels` versions (STL, ACF, Ljung-Box, KPSS) are what you'll use most for EDA.
- **Missing equivalents.** `gg_season` and `gg_subseries` have no direct equivalent, so write small pandas and seaborn helpers.
 