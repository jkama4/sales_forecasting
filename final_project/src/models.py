"""Model functions that are reused for the final forecast (notebook 09).

Each function takes the data dict from afcs.load_data() and an `origin`
(the last day the model may see, 1-based day number = 0-based column count)
and returns an (items, 28) forecast array.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import afcs

H = afcs.H


# ------------------------------------------------------------------ benchmark
def mean28_item_weekday(D, origin):
    Y = D["Y"]
    return Y[:, origin - 28:origin].mean(1, keepdims=True) * afcs.weekday_profile(Y, origin)


# ------------------------------------------------------------------- ETS
def ets_per_item(D, origin, train_days=730):
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS, HistoricAverage
    sf = StatsForecast(models=[AutoETS(season_length=7, model="AZA", alias="ETS")], freq="D",
                       n_jobs=1, fallback_model=HistoricAverage())
    df = afcs.long_frame(D["Y"][:, :origin], D["items"], D["cal"].date.values, origin - train_days, origin)
    return np.clip(afcs.wide_from_sf(sf.forecast(df=df, h=H), D["items"], "ETS"), 0, None)


# ---------------------------------------------------- intermittent demand
def tsb_weekday(D, origin, train_days=730, alpha_d=0.1, alpha_p=0.1):
    """TSB (Teunter-Syntetos-Babai) level, shaped by the item's weekday profile."""
    from statsforecast import StatsForecast
    from statsforecast.models import TSB
    sf = StatsForecast(models=[TSB(alpha_d=alpha_d, alpha_p=alpha_p, alias="TSB")], freq="D", n_jobs=1)
    df = afcs.long_frame(D["Y"][:, :origin], D["items"], D["cal"].date.values, origin - train_days, origin)
    F = afcs.wide_from_sf(sf.forecast(df=df, h=H), D["items"], "TSB")
    return F * afcs.weekday_profile(D["Y"], origin)


# ------------------------------------------ dynamic regression, top-down
def price_index(D, origin):
    Y, price = D["Y"], D["price"]
    med = np.nanmedian(price[:, :origin], axis=1, keepdims=True)
    rel = np.where(np.isfinite(price), price / med, 1.0)
    w = Y[:, origin - 365:origin].sum(1)
    w = w / w.sum()
    return np.log((rel * w[:, None]).sum(0))


def dr_store_total(D, origin, K, order, use_price=False, train_days=730):
    """Store total = calendar regressors (+ K Fourier pairs) + stationary ARMA errors."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    C = afcs.calendar_features(D["cal"], K=max(K, 1))
    cols = afcs.regressor_names(K=K)
    if use_price:
        C["log_price_index"] = price_index(D, origin)
        cols = cols + ["log_price_index"]
    total = D["Y"][:, :origin].sum(0)
    lo = origin - train_days
    m = SARIMAX(total[lo:origin], exog=C.loc[lo:origin - 1, cols].values, order=tuple(order),
                trend="c").fit(disp=False, maxiter=300)
    return m.forecast(H, exog=C.loc[origin:origin + H - 1, cols].values)


def top_down(D, origin, tot_fc):
    Y = D["Y"]
    share = Y[:, origin - 28:origin].sum(1) / Y[:, origin - 28:origin].sum()
    F = share[:, None] * afcs.weekday_profile(Y, origin)
    return np.clip(F * (tot_fc / np.maximum(F.sum(0), 1e-9))[None, :], 0, None)


# ------------------------------------------------------- global LightGBM
LGB_PARAMS = dict(objective="tweedie", tweedie_variance_power=1.1, n_estimators=600, learning_rate=0.03,
                  num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, verbose=-1, random_state=0)


def _roll(M, w, fn="mean"):
    r = pd.DataFrame(M.T).rolling(w, min_periods=1)
    return getattr(r, fn)().values.T


def lgb_frame(D, origin, train_days=730, use_price=True):
    """Feature table for every (item, day) in the training window and the 28 forecast days.

    All features for day t use only sales up to t-28 (or up to the origin), so the
    28 days can be predicted in one pass with no recursion and no leakage.
    """
    Y, price, first = D["Y"], D["price"], D["first"]
    n = len(Y)
    end = origin + H
    M = np.full((n, end), np.nan)
    M[:, :origin] = Y[:, :origin]

    def lag(L):
        out = np.full_like(M, np.nan)
        out[:, L:] = M[:, :-L]
        return out

    feats = {f"lag{L}": lag(L) for L in (28, 35, 42, 49, 56, 364)}
    s28 = feats["lag28"]
    s28f = np.nan_to_num(s28)
    for w in (7, 28, 56, 112):
        feats[f"rm{w}"] = _roll(s28f, w)
    feats["rsd28"] = _roll(s28f, 28, "std")
    feats["zero28"] = _roll((s28 == 0).astype(float), 28)
    if use_price:
        P = price[:, :end]
        med = np.nanmedian(price[:, :origin], axis=1, keepdims=True)
        feats["price"] = P
        feats["relp"] = P / med
        Pp = np.full_like(P, np.nan); Pp[:, 7:] = P[:, :-7]
        feats["pchg7"] = P / Pp - 1
        feats["prmax"] = P / pd.DataFrame(P.T).rolling(91, min_periods=1).max().values.T

    C = afcs.calendar_features(D["cal"], K=1).iloc[:end]
    day = np.arange(end)
    lo = origin - train_days
    keep_days = day[lo:end]
    item_idx = np.repeat(np.arange(n), len(keep_days))
    day_idx = np.tile(keep_days, n)
    df = pd.DataFrame({"item": item_idx, "d": day_idx})
    for k, v in feats.items():
        df[k] = v[:, lo:end].ravel()
    for c in ["wday", "month", "mday", "snap", "xmas"] + [f"ev_{e}" for e in afcs.EVENT_TYPES]:
        df[c] = C[c].values[day_idx]
    df["age"] = day_idx - first[item_idx]
    df["y"] = M[:, lo:end].ravel()
    df = df[df.age >= 0]
    df["item"] = df["item"].astype("category")
    return df


def lgb_global(D, origin, use_price=True, params=None, return_model=False):
    import lightgbm as lgb
    df = lgb_frame(D, origin, use_price=use_price)
    feats = [c for c in df.columns if c not in ("y", "d")]
    trn, tst = df[df.d < origin], df[df.d >= origin]
    m = lgb.LGBMRegressor(**(params or LGB_PARAMS))
    m.fit(trn[feats], trn.y)
    F = np.zeros((len(D["Y"]), H))
    F[tst.item.astype(int).values, tst.d.values - origin] = m.predict(tst[feats])
    F = np.clip(F, 0, None)
    if return_model:
        return F, pd.Series(m.booster_.feature_importance("gain"), feats).sort_values(ascending=False)
    return F


# ------------------------------------------------------------- combining
def reconcile_to(F_items, total_fc):
    """Scale item forecasts so that each day sums to the store-level forecast."""
    return F_items * (total_fc / np.maximum(F_items.sum(0), 1e-9))[None, :]


# ----------------------------------------------------- stock-out handling
def stockout_flags(D, origin, min_run=5, p_cut=0.01):
    """Flag zero-runs too long to be chance under Poisson(recent mean)."""
    Y, first = D["Y"], D["first"]
    n = len(Y)
    S = np.zeros((n, origin), bool)
    for i in range(n):
        y = Y[i, :origin]
        j = first[i]
        while j < origin:
            if y[j] == 0:
                k = j
                while k < origin and y[k] == 0:
                    k += 1
                L = k - j
                base = y[max(first[i], j - 112):j]
                lam = base.mean() if len(base) >= 28 else 0
                if L >= min_run and lam > 0 and np.exp(-lam * L) < p_cut:
                    S[i, j:k] = True
                j = k
            else:
                j += 1
    return S


def mean28_instock_weekday(D, origin):
    Y = D["Y"]
    S = stockout_flags(D, origin)
    y28 = Y[:, origin - 28:origin].copy(); y28[S[:, origin - 28:origin]] = np.nan
    y112 = Y[:, origin - 112:origin].copy(); y112[S[:, origin - 112:origin]] = np.nan
    with np.errstate(all="ignore"):
        m = np.nanmean(y28, 1)
        m = np.where(np.isnan(m), np.nanmean(y112, 1), m)
    return np.nan_to_num(m)[:, None] * afcs.weekday_profile(Y, origin)


# ------------------------------------- per-item dynamic regression (dense)
ITEM_COLS = ["xmas", "snap"] + [f"wd{k}" for k in range(2, 8)] + [f"ev_{e}" for e in afcs.EVENT_TYPES]


def hybrid_dr(D, origin, td_items, train_days=730):
    """Per-item regression with ARIMA errors for dense items; `td_items` for the rest."""
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA, HistoricAverage
    Y, price, items, first = D["Y"], D["price"], D["items"], D["first"]
    C = afcs.calendar_features(D["cal"], K=1)
    dates = D["cal"].date.values
    idx = np.where(afcs.dense_mask(afcs.classify(Y, first, origin)))[0]
    med = np.nanmedian(price[:, :origin], 1, keepdims=True)
    lrel = np.log(np.where(np.isfinite(price), price / med, 1.0))
    lo = origin - train_days
    frames, futs = [], []
    for i in idx:
        f = pd.DataFrame({"unique_id": items[i], "ds": dates[lo:origin], "y": Y[i, lo:origin]})
        g = pd.DataFrame({"unique_id": items[i], "ds": dates[origin:origin + H]})
        for c in ITEM_COLS:
            f[c] = C[c].values[lo:origin]; g[c] = C[c].values[origin:origin + H]
        f["log_relp"] = lrel[i, lo:origin]; g["log_relp"] = lrel[i, origin:origin + H]
        frames.append(f); futs.append(g)
    sf = StatsForecast(models=[AutoARIMA(season_length=7, max_p=2, max_q=2, max_P=1, max_Q=1, alias="DRi")],
                       freq="D", n_jobs=1, fallback_model=HistoricAverage())
    fc = sf.forecast(df=pd.concat(frames), h=H, X_df=pd.concat(futs))
    F = td_items.copy()
    F[idx] = np.clip(afcs.wide_from_sf(fc, items[idx], "DRi"), 0, None)
    return F


# ------------------------------------------------ SARIMA on the store total
SARIMA_ORDER, SARIMA_SEASONAL = (1, 0, 1), (0, 1, 1, 7)     # chosen by AICc in notebook 04


def sarima_store_total(D, origin, train_days=730):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    t = D["Y"][:, origin - train_days:origin].sum(0).astype(float)
    return SARIMAX(t, order=SARIMA_ORDER, seasonal_order=SARIMA_SEASONAL).fit(disp=False).forecast(H)
