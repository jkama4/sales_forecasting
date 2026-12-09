# AFCS final project: the approach (what's expected, which analyses, which techniques, and why)

Written 8 Dec 2026 for Vamsi. Read alongside [AFCS-study-guide.md](AFCS-study-guide.md), which explains each method in detail.

---

## 1. What the assignment expects

**The deliverable:** 28-day point forecasts (F1 to F28) for all 823 FOODS_3 items at store TX_3, a report of at most 12 pages (ACM two-column), the code as a ZIP, and a presentation. The evaluation file is only for scoring, never for training.

**What earns the marks:** there's no hidden "right model". The course is built around one workflow (Lecture 3: *tidy, visualise, specify, estimate, evaluate, forecast*), and the project checks whether you can apply it to a hard, real dataset and justify every choice. In practice, a strong submission shows five things:

1. **You understand the data.** Its patterns, problems (zeros, new items, closures) and the drivers you can use (weekday, SNAP, events, price).
2. **You benchmark properly.** Simple methods first, so any claim that a model is "good" has a reference point.
3. **You apply the course's model families correctly.** That means ETS, ARIMA, regression, regression with ARIMA errors and a global model, with their assumptions checked rather than just run.
4. **You evaluate fairly.** Same validation setup for every model, metrics that make sense for zeros, and no leakage.
5. **You explain results and limits.** Why one method won, where all of them fail, and what you'd do next.

A model that wins with no explanation scores lower than a careful comparison where the explanation is sound.

### What's already done in the team repo
Jayden built the data side: loading, a wide-to-long reshape, one table joining sales, calendar, SNAP, an event flag and weekly price, a plot helper, and first exploration (price range per item, zero share per item, when each item started selling). There are no benchmarks, models, evaluation code, forecasts or report yet. So the team has the foundation; the approach below is everything that sits on top of it.

---

## 2. Analyses to run (exploration), and what each one is for

Each analysis should end in a sentence like "therefore we will …". That link from finding to modelling choice is what graders look for.

| # | Analysis | Course link | What it tells you | Decision it drives |
|---|---|---|---|---|
| 1 | **Time plot of the store total** (sum of all items), 2011 to 2016 | L1 | Overall level, trend, yearly pattern, Christmas closures | Need for trend and yearly terms; Christmas as a known zero |
| 2 | **Weekly seasonal plot / mean sales by weekday** | L1 | Weekend peak (Sunday about 35% above Wednesday) | Weekly seasonality (m = 7) in every model |
| 3 | **STL decomposition with periods 7 and 365** on the store total | L2, L7 | How strong the weekly and yearly components are; how the remainder behaves | Whether yearly Fourier terms are worth adding; additive vs multiplicative |
| 4 | **ACF and PACF** of the store total and of a few single items | L1, L6 | Total: clear spikes at 7, 14, 21. Single sparse items: almost white noise | Aggregates suit SARIMA; per-item structure is weak, so averages and global models matter |
| 5 | **Zero share and intermittency classes** (ADI and CV², or just % zero days) | L2 features | 62% zeros overall; 480 intermittent, 229 lumpy, 77 smooth, 37 erratic items | No MAPE, no logs without +1, additive ETS only; report results per class |
| 6 | **Item lifecycle**: leading zeros before the first sale or first price (Jayden started this) | L2 adjustments | 609 items have leading zeros (median 96 days) that aren't real demand | Trim each series to start at its first sale or first price |
| 7 | **SNAP effect**: mean sales on SNAP vs non-SNAP days | L4 | SNAP days are about 14% higher | Include `snap_TX` as a predictor |
| 8 | **Event effects**: sales on each event day vs a 28-day rolling median | L4 interventions | Christmas ≈ 0; Super Bowl ×1.5; Labor Day ×1.3; Halloween slightly lower | Separate dummies per event or event type, not one "is_event" flag |
| 9 | **Price vs sales** per item: price changes and relative price | L4 log-log | Whether price cuts cause spikes (elasticity) | Price features (relative price, % change) in the regression and global models |
| 10 | **Recent level shift**: last weeks of training vs the validation window | L3 | Sales rose about 13% in the test windows; 20 items explain about 60% of it | Refit on all allowed data before the final forecast; prices likely explain part of it |
| 11 | **Feature scan across all items** (`feat_stl`: strength of trend and seasonality) | L2 | Most items have weak trend and seasonality; the total has strong weekly seasonality | Justifies the mix of local and global models |

Five or six of these make the exploration section of the report. The rest can go in an appendix or the presentation.

---

## 3. Techniques to use, and why

Use the model families in increasing complexity. Each step has a reason to exist that comes from the data analysis above.

### 3.1 Benchmarks (Lecture 3): the bar every model must beat
- **Mean** of the (trimmed) history, **naive** (last value), **seasonal naive** (same weekday last week), and a strong practical one: **mean of the last 28 days × weekday profile**.
- Why: Lecture 3 says every forecast needs benchmarks. On sparse data they are also very hard to beat. Example on the validation window (25 Apr to 22 May 2016): recent mean × weekday RMSE 2.93, seasonal naive 3.68, naive 4.11.
- What to report: the benchmark table, and the observation that averages beat "copy the last value" methods because single days are mostly noise.

### 3.2 Exponential smoothing, ETS (Lecture 5), one model per item
- Fit **additive ETS only**, e.g. ETS(A,N,A) with m = 7, or let auto-ETS choose among the 6 fully additive models. Multiplicative ETS can't handle zeros.
- Also try **STL + ETS**: remove weekly seasonality with STL, forecast the rest with ETS, then add seasonality back (as in Lab 6).
- Why: ETS weights recent data more, which suits the recent level shift. On sparse items it behaves like a smoothed average, which connects nicely with why the benchmarks are strong.
- What to report: share of items where auto-ETS picks each model, typical α (small α means heavy smoothing), and accuracy vs benchmarks.

### 3.3 ARIMA / SARIMA (Lectures 6-7)
- **On the store total** (or department total): seasonal difference at lag 7, KPSS test, ACF/PACF to propose a SARIMA, compare with auto-ARIMA by AICc, check residuals with Ljung-Box. This is where you show the full Box-Jenkins workflow on data where it works.
- **Per item**: auto-ARIMA, fast with `statsforecast`. Expect many items to end up as ARIMA(0,0,0) with a constant (a mean) or a low-order ARMA.
- Why: shows you understand stationarity and autocorrelation, and gives honest evidence that per-item autocorrelation is weak.
- Watch out: don't compare AICc across models with different differencing, or between ETS and ARIMA. Use the validation scores for that.

### 3.4 Regression with ARIMA errors / dynamic regression (Lectures 4 and 7): the core of the project
- **Model**: sales = weekday dummies + SNAP + event dummies + yearly Fourier terms (K chosen by AICc) + price features + ARIMA errors.
- **Where**: on the store total and department total for interpretation, and per item for the denser items.
- **Why this is the centrepiece**: the brief explicitly mentions price, promotions, day of week and events as explanatory variables. This is the course's method for using them while still handling autocorrelation. All calendar predictors are known in advance, so forecasting with them is straightforward (Lecture 7).
- What to report: a coefficient table (SNAP effect, weekday effects, event effects, price elasticity from a log-log term), predictor selection by AICc, and residual checks.
- Turning aggregate forecasts into item forecasts (optional): split the total by each item's recent share ("top-down"). That's a simple form of hierarchical forecasting, worth one paragraph.

### 3.5 Global model (Lecture 7 and Lab 7): one model for all 823 items
- **LightGBM** (or XGBoost) trained on all items stacked together. Features:
  - lags of 28 days or more, so all 28 days can be forecast in one go without feeding predictions back in
  - rolling means and spread over 7, 28 and 112 days
  - share of recent zero days
  - weekday, day of month, month
  - SNAP and event dummies
  - price, price relative to the item's usual price, and price change
  - the item ID
- Use a **Tweedie or Poisson loss**: designed for non-negative counts with many zeros.
- Why: Lecture 7 names Walmart as the example of "related time series", where one shared model learns from many short, sparse series. It's also what won the M5 competition this data comes from.
- Honest finding so far: my quick version (no prices, no tuning) scored RMSE 3.08, about the same as the best benchmark. So prices and tuning are what will decide whether it adds value. That's a perfectly good thing to report either way.
- Leakage rules (Lab 7): any scaling or feature built only from data before the forecast origin.

### 3.6 Combining forecasts
- Average the best two or three models (e.g. ETS + regression + LightGBM). Averaging usually beats each single model because their errors partly cancel.
- What to report: the combination vs its parts.

### 3.7 Optional extensions (mention only if time allows)
- **Croston / TSB**: methods built for intermittent demand.
- **Hierarchical reconciliation** (fpp3 ch. 11): make item, department and store forecasts add up.
- **N-BEATS or TFT** from Lab 7.
- **VAR and Prophet** aren't a good fit: VAR doesn't scale to 823 series, and the slides say Prophet rarely wins. One sentence explaining why you left them out shows judgement.

---

## 4. How to evaluate (Lecture 3)

- **Rolling-origin cross-validation**: several 28-day windows at the end of the training data (e.g. forecast origins d_1829, d_1857, d_1885, d_1913). Every model uses exactly the same windows.
- **Metrics**:
  - RMSE: rewards getting the average right, the best main metric for sparse data.
  - MAE: minimised by the median, so it can favour predicting zeros. Report it, but explain this.
  - RMSSE or MASE: scaled per item, so items with different volumes are comparable; RMSSE is what M5 used.
  - **No MAPE or sMAPE**: they divide by zero on zero-sales days. Saying this explicitly is an easy point.
- **Break the results down**: by intermittency class (smooth vs intermittent), by horizon (day 1 vs day 28), and for the store total.
- **Residual checks** (ACF, Ljung-Box) for the aggregate models and a few example items. Summarise across items (e.g. % of items passing) instead of 823 plots.
- **Final forecast**: refit the chosen model on all allowed data (train + validation), forecast 28 days, clip negatives to 0, write the submission file. Score on the evaluation file once, at the very end.

---

## 5. How it fits in the report (12 pages)

1. **Introduction**: task, why it matters, why it's hard (intermittency, events, price effects).
2. **Data and exploration**: the key analyses from section 2, each ending in a modelling decision.
3. **Methods**: benchmarks, ETS, ARIMA, regression with ARIMA errors, global LightGBM, combination. For each: what it does, why it suits this data, its assumptions, how parameters were chosen.
4. **Evaluation design**: CV windows, metrics and why, leakage rules.
5. **Results**: one main comparison table, results by item class, a forecast plot, residual diagnostics, the regression coefficients (SNAP, events, price).
6. **Discussion**: what worked and why, the level shift, the effect of prices, limitations, next steps.
7. **GenAI disclosure** (per member, tool and purpose) and references.

---

## 6. Things to confirm first

1. **The metric** used for grading, and **which 28 days** the submission forecasts (most likely: tune on d_1914-1941, refit, forecast d_1942-1969).
2. **The prices file**: Jayden has it; you don't yet.
3. The file-name mismatch in `constants.py` (`...afcs2025` vs `...afcs2026`).
