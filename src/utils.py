import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from pathlib import Path, PosixPath

from typing import List, Dict


def setup_dataframes(csv_files: Dict[str, Path]) -> Dict[str, pd.DataFrame]:
    return {name: pd.read_csv(path) for name, path in csv_files.items()}


def clean_ids(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df[col].apply(lambda s: s.removesuffix("_TX_3_validation"))


def wide_sales(train: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    """Units sold per item (rows) and day number (columns), training days followed by the validation days."""
    wide = train.merge(validation, on="id").set_index("id")
    wide.index = wide.index.str.removesuffix("_TX_3_validation")
    wide.columns = wide.columns.str[2:].astype(int)
    return wide


def reshape_sales_df(sales: pd.DataFrame) -> pd.DataFrame:
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    sales[day_cols] = sales[day_cols].astype("int16")
    long = sales.melt(id_vars="id", value_vars=day_cols,
        var_name="d", value_name="sales")
    long["d"] = long["d"].str[2:].astype("int16")
    return long


def plot_items(
    data: pd.DataFrame,
    items: List[str],
    start: str | None = None,
    days: int | None = None
) -> None:

    fig, axes = plt.subplots(
        len(items), 1,
        figsize=(10, 3 * len(items)),
        squeeze=False
    )
    zoom = start is not None
    for ax, item in zip(axes[:, 0], items):
        g = data[data["item_id"] == item].set_index("date")
        if zoom:
            end = pd.Timestamp(start) + pd.Timedelta(days=days - 1)
            g = g.loc[start:end]

        (l1,) = ax.plot(g.index, g["sales"], color="C0", lw=1,
                        marker="o" if zoom and days <= 60 else None,
                        label="units sold (left axis)")
        ax.set_ylabel("units sold", color="C0")
        ax.tick_params(axis="y", colors="C0")

        ax2 = ax.twinx()
        (l2,) = ax2.plot(g.index, g["sell_price"], color="C1", lw=1.5,
                         label="price (right axis)")
        ax2.set_ylabel("price", color="C1")
        ax2.tick_params(axis="y", colors="C1")

        ax.legend(handles=[l1, l2], loc="upper left")
        ax.set_title(item)
        if zoom and days <= 14:
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    fig.tight_layout()


def weekday_profile(history: np.ndarray, weeks: int = 52) -> np.ndarray:
    """Per item, average sales on each weekday over the last `weeks` weeks divided by the overall average (items x 7, 1 for items without sales)."""
    per_weekday = history[:, -7 * weeks:].reshape(len(history), weeks, 7).mean(axis=1)
    return np.divide(per_weekday, per_weekday.mean(axis=1, keepdims=True), out=np.ones_like(per_weekday),
                     where=per_weekday.sum(axis=1, keepdims=True) > 0)


def croston(history: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """Croston per item: smoothed size of a sale divided by the smoothed number of days between sales (one value per item)."""
    sold = history > 0
    size = np.array([row[row > 0].mean() if (row > 0).any() else 0.0 for row in history])
    interval = history.shape[1] / np.maximum(sold.sum(axis=1), 1)
    days_since = np.ones(len(history))
    for t in range(history.shape[1]):
        s = sold[:, t]
        size = np.where(s, size + alpha * (history[:, t] - size), size)
        interval = np.where(s, interval + alpha * (days_since - interval), interval)
        days_since = np.where(s, 1, days_since + 1)
    return size / interval


def tsb(history: np.ndarray, alpha_d: float = 0.1, alpha_p: float = 0.1) -> np.ndarray:
    """TSB per item: smoothed probability of a sale times the smoothed size of a sale (one value per item)."""
    sold = history > 0
    size = np.array([row[row > 0].mean() if (row > 0).any() else 0.0 for row in history])
    prob = sold.mean(axis=1)
    for t in range(history.shape[1]):
        s = sold[:, t]
        prob = prob + alpha_p * (s - prob)
        size = np.where(s, size + alpha_d * (history[:, t] - size), size)
    return prob * size
