# Forecasting 28 days of sales for 823 food items at one Walmart store

**AFCS final project.** Task: forecast daily unit sales for **23 May – 19 June 2016** for all **823 FOODS_3 items** in store **TX_3** (Texas), in the format of `sample_submission_afcs2026.csv`.

**Answer:** [`submission/forecast_submission.csv`](submission/forecast_submission.csv), an equal-weight average of three models (TSB × weekday, top-down SARIMA, hybrid regression with ARIMA errors). It beat every single model and the best benchmark both in cross-validation and on the evaluation period.

---

## How to read this project

Read the notebooks in order. Each one starts with the question it answers and ends with what it found and what that means for the next step. Everything is already run, so you can read the outputs without running anything.

| # | Notebook | Question it answers |
|---|---|---|
| 01 | [Task and data](notebooks/01_task_and_data.ipynb) | What exactly is forecast, which files may be used, what does an item look like? |
| 02 | [Exploratory analysis](notebooks/02_exploratory_analysis.ipynb) | Which patterns must a model capture? (zeros, weekly cycle, SNAP, events, autocorrelation) |
| 03 | [Benchmarks and evaluation design](notebooks/03_benchmarks_and_evaluation_design.ipynb) | How are models judged fairly, and what score must they beat? |
| 04 | [ETS and SARIMA](notebooks/04_ets_and_sarima.ipynb) | Do the classical model families work, per item and on the store total? |
| 05 | [Regression with ARIMA errors](notebooks/05_dynamic_regression.ipynb) | What do weekday, SNAP, events, yearly season and price do to sales? |
| 06 | [Intermittent and global models](notebooks/06_intermittent_and_global_models.ipynb) | Do methods made for sparse items (Croston, TSB) or one global LightGBM help? |
| 07 | [Stock-outs and prices](notebooks/07_stockouts_and_prices.ipynb) | Why was the last validation window so hard? |
| 08 | [Cross-validation and ensemble](notebooks/08_cross_validation_and_ensemble.ipynb) | Which model, or combination, should make the final forecast? |
| 09 | [Final forecast](notebooks/09_final_forecast.ipynb) | Refit on all allowed data, write the submission, score it once. |

---

## The story in eight steps

### 1. The data is mostly zeros
823 items, 1,941 days of allowed history (29 Jan 2011 – 22 May 2016). The average item sells **1.9 units a day** and **62% of item-days are zero**. By the Syntetos–Boylan scheme, **709 items are intermittent or lumpy**; only 114 sell on most days. 609 items start with a block of zeros because they were not on the shelf yet.

→ We use **RMSE** as the main metric (plus MAE and the scaled RMSSE), **never MAPE** (it divides by zero), and only additive models.

### 2. There is real structure, mostly in the aggregate
![store total](figures/02_store_total.png)

* **Weekly cycle:** Sunday sells 39% more than Wednesday.
* **SNAP days** (food-stamp payments) lift the store by about **14%**.
* **Events** differ: Christmas is a closure (0 sales), the Super Bowl ×1.5, New Year ×0.83.
* **Yearly wave**, and a level that grows from about 1,400 to 1,700 units/day.
* The **store total** has strong autocorrelation at lags 7, 14, 21; a **single item is close to white noise**.

→ Model the aggregate with time-series methods, use calendar regressors, and expect simple averages to be hard to beat per item.

### 3. A fair test and the bar to beat
Four rolling 28-day windows (origins d_1829, d_1857, d_1885, d_1913); every model forecasts all 28 days at once using only data before the origin. The best of six benchmarks is **"mean of the last 28 days × the item's weekday profile": RMSE 2.782**. Copying single days (naive 3.88, seasonal naive 3.47) is far worse, because one day of a sparse item is mostly noise.

### 4. Classical models: aggregate beats per-item
| Model | Mean RMSE |
|---|---|
| Top-down SARIMA(1,0,1)(0,1,1)₇ on the store total | **2.772** |
| AutoARIMA per item | 2.871 |
| ETS per item (92% get ETS(A,N,A), median α = 0.05) | 2.959 |

The full Box–Jenkins workflow (KPSS, ACF/PACF, AICc, Ljung–Box) is shown on the store total. Splitting the store forecast to items by their recent share and weekday profile beats modelling each noisy item separately.

### 5. The centrepiece: regression with ARIMA errors
Store total = weekday dummies + SNAP + Christmas + event types + yearly Fourier terms + ARMA(1,0) errors. K = 5 Fourier pairs chosen by AICc with the error order fixed.

| Effect (vs an average day) | |
|---|---|
| Christmas | −70% |
| SNAP day | **+12%** |
| Sunday vs Saturday | +7% |
| Tuesday–Thursday vs Saturday | about −24% |
| Event types | small, mostly not significant |

A plain regression leaves residuals that drift for weeks (Ljung–Box p ≈ 0); ARMA errors fix most of that. The **store price index makes things worse**: its coefficient comes out positive because prices and sales both drifted upwards, and adding it raises AICc and breaks the out-of-sample forecasts. As a forecaster, the regression roughly ties the benchmark (item RMSE 2.787, store-total RMSE 211 vs 212), but its value is that it **explains** the drivers. Per-item regressions for the 114 dense items overfit (3.001).

### 6. Sparse items and a global model
* **TSB × weekday** (an intermittent-demand method that lowers its forecast during long zero runs) is the **best single model: 2.752**. Croston is worse because it does not react when an item stops selling.
* **Global LightGBM** (one model for all items; lags, rolling means, calendar, price; Tweedie loss) scores 3.046. With one store and 823 items, and 28-day-old features, it cannot beat a fresh 28-day average. Its most important features are the rolling means; price features rank near the bottom.

### 7. Why the last window was hard: stock-outs, not price
![level shift](figures/07_level_shift.png)

Sales jumped **+13%** in the validation window (25 Apr – 22 May). 185 items had a suspected stock-out (a zero run too long to be chance) in the last four training weeks, and they account for **46% of the jump**: they came back. Items with a 5%+ price cut explain only **6%**. Demand does respond to price (pooled elasticity about −0.9 with item and week fixed effects), but prices change too rarely to matter much. A "skip stock-out days" benchmark does not help, because we cannot know which items will be restocked.

### 8. Combining, and the final result
All 91 combinations of 2–4 models from a pool of seven were scored; the winner was chosen **on windows 1–3 only**: **TSB × weekday + top-down SARIMA + hybrid dynamic regression**. Reconciling it to the regression's store total was tested the same way and rejected (slightly worse).

![leaderboard](figures/08_leaderboard.png)

| | Cross-validation (4 windows) | Evaluation period (23 May – 19 Jun) |
|---|---|---|
| **Final ensemble** | **2.742** | **3.489** |
| TSB × weekday | 2.752 | 3.490 |
| Best benchmark | 2.782 | 3.555 |
| Top-down SARIMA | 2.772 | 3.579 |

The evaluation file was read **once**, after the submission was written (notebook 09). The ensemble is the best method there too, **1.9% better than the best benchmark**, and the ranking matches cross-validation.

![final vs actual](figures/09_final_vs_actual.png)

---

## Limitations and what we would do next
* **Stock-outs** are the biggest source of error. Inventory data, or a model of the restock probability, would help more than any model change.
* The gain over a well-designed average is real but small (1–2%). For sparse daily data that is normal: most day-to-day variation is noise.
* No prediction intervals are reported; the residual checks show they would be too narrow for the store-level models.
* LightGBM was not tuned on the test windows on purpose. Pooling more stores (as in the full M5 data) is what would make a global model shine.
* Not used, on purpose: **MAPE** (zeros), **multiplicative ETS / log models** (zeros), **VAR** (does not scale to 823 series), **Prophet** (rarely competitive on this kind of data).

---

## Folder layout
```
notebooks/      01–09, run, with outputs: the story
src/afcs.py     data loading, calendar regressors, CV windows, metrics (shared by all notebooks)
src/models.py   the model functions reused for the final forecast
src/run_item_arima.py   per-item AutoARIMA in parallel (slow part, cached)
figures/        every figure, numbered by notebook
results/        tables (CSV) for every comparison; cv_forecasts/ holds every model's CV forecasts
submission/     forecast_submission.csv  ← the deliverable
reference/      the earlier approach notes and prototype scripts this build started from
data/           the course CSV files (not committed to git)
```

## Rerunning
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
Put the six course CSVs in `data/`, open the notebooks in VS Code with the `.venv` interpreter, and run them in order. Everything runs in a few minutes except per-item ARIMA (notebook 04, about 6 minutes on 15 cores, cached in `results/cache/`).
