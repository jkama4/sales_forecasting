"""Shared helpers for the AFCS final project.

Everything the notebooks have in common lives here so that every model is
loaded, evaluated and saved in exactly the same way:

* load_data()       -> sales matrix, calendar, daily prices
* calendar_features -> weekday / SNAP / event / Fourier regressors
* ORIGINS, H        -> the rolling 28-day cross-validation windows
* metrics()         -> RMSE, MAE, RMSSE, per class, store total, bias
* save_cv / load_cv -> forecasts of every model for every window

Rule that is never broken: sales_test_evaluation_afcs_2026.csv is only read by
`load_evaluation()`, which is only called once, at the very end of notebook 09.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"
RES = ROOT / "results"
CVDIR = RES / "cv_forecasts"
for p in (FIG, RES, CVDIR):
    p.mkdir(parents=True, exist_ok=True)

H = 28                                  # forecast horizon (days)
ORIGINS = [1829, 1857, 1885, 1913]      # last observed day of each CV window
T_ALLOWED = 1941                        # train (1..1913) + validation (1914..1941)


# --------------------------------------------------------------------------- data
def load_data():
    """Return a dict with everything that may be used for modelling.

    Y      : (823, 1941) float array, daily unit sales d_1 .. d_1941
    ids    : submission ids ("FOODS_3_001_TX_3_validation", ...)
    items  : item ids ("FOODS_3_001", ...)
    cal    : calendar for d_1 .. d_1969 (the forecast days are included,
             calendar information is known in advance)
    price  : (823, 1969) daily shelf price (NaN when the item was not listed)
    first  : index of each item's first sale (0-based)
    """
    tr = pd.read_csv(DATA / "sales_train_validation_afcs2026.csv").set_index("id")
    va = pd.read_csv(DATA / "sales_test_validation_afcs2025.csv").set_index("id").loc[tr.index]
    Y = np.hstack([tr.values, va.values]).astype(float)
    ids = tr.index.values
    items = tr.index.str.replace("_TX_3_validation", "", regex=False).values

    cal = pd.read_csv(DATA / "calendar_afcs2026.csv")
    cal["date"] = pd.to_datetime(cal["date"], format="%m/%d/%Y")
    cal["d"] = np.arange(1, len(cal) + 1)

    sp = pd.read_csv(DATA / "sell_prices_afcs2026.csv")
    pw = sp.pivot_table(index="item_id", columns="wm_yr_wk", values="sell_price").reindex(items)
    price = pw.reindex(columns=cal["wm_yr_wk"].values).values.astype(float)

    first = np.argmax(Y > 0, axis=1)
    return dict(Y=Y, ids=ids, items=items, cal=cal, price=price, first=first)


def load_evaluation(ids):
    """The scoring file. Used ONCE, after the final forecast is written."""
    ev = pd.read_csv(DATA / "sales_test_evaluation_afcs_2026.csv").set_index("id").loc[ids]
    return ev.values.astype(float)


# ------------------------------------------------------------- intermittency classes
def classify(Y, first, origin):
    """Syntetos-Boylan classes using only data before `origin`.

    ADI  = average gap between non-zero days, CV2 = squared CV of non-zero sizes.
    smooth (ADI<1.32, CV2<0.49), erratic (ADI<1.32, CV2>=0.49),
    intermittent (ADI>=1.32, CV2<0.49), lumpy (ADI>=1.32, CV2>=0.49).
    """
    out = []
    for i in range(len(Y)):
        y = Y[i, first[i]:origin]
        nz = y[y > 0]
        adi = len(y) / max(len(nz), 1)
        cv2 = (nz.std() / nz.mean()) ** 2 if len(nz) > 1 else 0.0
        if adi < 1.32:
            out.append("smooth" if cv2 < 0.49 else "erratic")
        else:
            out.append("intermittent" if cv2 < 0.49 else "lumpy")
    return np.array(out)


def dense_mask(classes):
    """Frequent sellers (smooth + erratic) vs sparse sellers (intermittent + lumpy)."""
    return np.isin(classes, ["smooth", "erratic"])


# ------------------------------------------------------------ calendar regressors
EVENT_TYPES = ["Sporting", "Cultural", "National", "Religious"]


def calendar_features(cal, K=4):
    """Regressors that are known in advance for any future day."""
    C = pd.DataFrame({"d": cal["d"].values, "date": cal["date"].values})
    C["wday"] = cal["wday"].values                     # 1 = Saturday ... 7 = Friday
    C["month"] = cal["month"].values
    C["mday"] = cal["date"].dt.day.values
    C["snap"] = cal["snap_TX"].values
    C["xmas"] = ((cal.date.dt.month == 12) & (cal.date.dt.day == 25)).astype(int).values
    for k in range(2, 8):
        C[f"wd{k}"] = (cal["wday"] == k).astype(int).values
    for et in EVENT_TYPES:
        C[f"ev_{et}"] = ((cal.event_type_1 == et) | (cal.event_type_2 == et)).astype(int).values
    t = np.arange(len(cal))
    for k in range(1, K + 1):
        C[f"sin{k}"] = np.sin(2 * np.pi * k * t / 365.25)
        C[f"cos{k}"] = np.cos(2 * np.pi * k * t / 365.25)
    return C


def regressor_names(K=4, weekdays=True, events=True):
    cols = ["xmas", "snap"]
    if weekdays:
        cols += [f"wd{k}" for k in range(2, 8)]
    if events:
        cols += [f"ev_{e}" for e in EVENT_TYPES]
    for k in range(1, K + 1):
        cols += [f"sin{k}", f"cos{k}"]
    return cols


WEEKDAY_NAMES = {1: "Sat", 2: "Sun", 3: "Mon", 4: "Tue", 5: "Wed", 6: "Thu", 7: "Fri"}


# ------------------------------------------------------------------ simple pieces
def weekday_profile(Y, origin, weeks=52):
    """Per-item weekday multipliers from the last `weeks` weeks, tiled over H days.

    Because 364 is a multiple of 7, position k of the profile lines up with day
    origin+k, so the profile can simply be tiled 4 times.
    """
    L = Y[:, origin - 7 * weeks:origin]
    prof = L.reshape(len(Y), weeks, 7).mean(1)
    prof = prof / np.maximum(prof.mean(1, keepdims=True), 1e-9)
    prof[prof.sum(1) == 0] = 1.0
    return np.tile(prof, H // 7)


def store_weekday_profile(Y, origin, weeks=52):
    L = Y[:, origin - 7 * weeks:origin].sum(0)
    prof = L.reshape(weeks, 7).mean(0)
    return np.tile(prof / prof.mean(), H // 7)


def long_frame(Y, ids, dates, lo, hi):
    """Long (unique_id, ds, y) frame for statsforecast, days lo..hi-1 (0-based)."""
    n = len(Y)
    return pd.DataFrame({
        "unique_id": np.repeat(ids, hi - lo),
        "ds": np.tile(dates[lo:hi], n),
        "y": Y[:, lo:hi].ravel(),
    })


def wide_from_sf(fc, ids, col):
    """statsforecast long output -> (n, H) array in the order of `ids`."""
    fc = fc.reset_index() if "unique_id" not in fc.columns else fc
    return fc.pivot(index="unique_id", columns="ds", values=col).loc[ids].values


# ----------------------------------------------------------------------- metrics
def rmsse_scale(Y, first, origin):
    """In-sample mean squared one-step naive error, from first sale to origin."""
    s = np.empty(len(Y))
    for i in range(len(Y)):
        y = Y[i, first[i]:origin]
        s[i] = np.mean(np.diff(y) ** 2) if len(y) > 1 else np.nan
    s[s == 0] = np.nan
    return s


def metrics(A, F, scale=None, classes=None):
    """All accuracy measures used in the project. A, F are (items, H)."""
    e = A - F
    r = {
        "RMSE": np.sqrt(np.mean(e ** 2)),
        "MAE": np.mean(np.abs(e)),
    }
    if scale is not None:
        r["RMSSE"] = np.nanmean(np.sqrt(np.mean(e ** 2, 1) / scale))
    if classes is not None:
        d = dense_mask(classes)
        r["RMSE dense"] = np.sqrt(np.mean(e[d] ** 2))
        r["RMSE sparse"] = np.sqrt(np.mean(e[~d] ** 2))
    r["Store-total RMSE"] = np.sqrt(np.mean((A.sum(0) - F.sum(0)) ** 2))
    r["Bias %"] = 100 * (F.sum() - A.sum()) / A.sum()
    return r


# ---------------------------------------------------------- saving cv forecasts
def slug(name):
    return "".join(c if c.isalnum() else "_" for c in name).strip("_").lower()


def save_cv(name, fc_by_origin):
    """Save {origin: (n, H) array} for one model."""
    np.savez_compressed(CVDIR / f"{slug(name)}.npz",
                        name=np.array(name),
                        **{str(o): np.clip(f, 0, None) for o, f in fc_by_origin.items()})


def load_cv(name=None):
    """Load one model (by name) or all models: {name: {origin: array}}."""
    out = {}
    for f in sorted(CVDIR.glob("*.npz")):
        z = np.load(f)
        nm = str(z["name"])
        out[nm] = {int(k): z[k] for k in z.files if k != "name"}
    return out[name] if name is not None else out


def evaluate_all(D, models=None):
    """Score every saved model on every CV window. Returns (per fold, mean)."""
    Y, first = D["Y"], D["first"]
    allfc = load_cv()
    if models is not None:
        allfc = {k: v for k, v in allfc.items() if k in models}
    rows = []
    for o in ORIGINS:
        A = Y[:, o:o + H]
        sc = rmsse_scale(Y, first, o)
        cl = classify(Y, first, o)
        for name, fc in allfc.items():
            if o in fc:
                r = metrics(A, fc[o], sc, cl)
                r.update(model=name, origin=o)
                rows.append(r)
    R = pd.DataFrame(rows)
    S = R.groupby("model").mean(numeric_only=True).drop(columns="origin").sort_values("RMSE")
    return R, S


# --------------------------------------------------------------------- plotting
def style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.figsize": (11, 4), "figure.dpi": 110, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "font.size": 10, "savefig.bbox": "tight", "savefig.dpi": 150,
    })


def savefig(fig, name):
    fig.savefig(FIG / name)
