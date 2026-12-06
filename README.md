# Sales Forecasting
For this project, I'd recommend using [Python (3.12.x)](https://www.python.org/downloads/). For 
managing dependencies, I always use [Poetry](https://python-poetry.org/docs/).
To install Poetry, simply use ```pip install poetry```.

To start, first clone the project, and then move to the project:

```
cd ~/path/to/project/sales_forecasting
```

The ```data``` directory is purposely left empty. You don't usually push your datasets along on
GitHub. Dowload the files the 
[Canvas](https://canvas.uva.nl/courses/59836/pages/final-project-sales-time-series-forecasting-also-see-the-actual-assignment), 
and add them to your own data directory. The data direcotory's contents are in the 
```.gitignore``` file, so you can safely push updates made after adding the datasets.

## No venv (not recommended)
To set up everything without  using a virtual env, which I strongly discourage, simply use 
```pip install requirements.txt```.

## Setting up the Environment
The first step is to install Poetry globally (if you haven't done so already):
```
pip install poetry
```

Move to the project directory:

```
cd ~/path/to/sales_forecasting # NOTE: NOT the one in /src !!!
```

Create the virtual environment:

```
poetry install
```

Activate it:

```
$(poetry env activate) # for macOS or Linux
poetry env activate # for Windows
```

Or use `poetry shell` as an alternative.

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
 