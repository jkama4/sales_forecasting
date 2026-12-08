import numpy as np
import pandas as pd

from sales_forecasting import utils


class FeatureTable:
    ID_SUFFIX = r"_TX_\d+_(validation|evaluation)$"

    def __init__(self, calendar: pd.DataFrame, prices: pd.DataFrame, sales: pd.DataFrame):
        self.calendar = calendar
        self.prices = prices
        self.sales = sales

    @staticmethod
    def clean_ids(df: pd.DataFrame, col: str) -> pd.Series:
        return df[col].str.replace(FeatureTable.ID_SUFFIX, "", regex=True)

    def _setup_calendar(self) -> pd.DataFrame:
        cal = self.calendar.copy()
        cal["date"] = pd.to_datetime(cal["date"], format="%m/%d/%Y")
        cal["is_event"] = cal[["event_name_1", "event_name_2"]].notna().any(axis=1)
        cal["d"] = np.arange(1, len(cal) + 1)
        return cal[["d", "date", "wm_yr_wk", "weekday", "snap_TX", "is_event"]]

    def _setup_prices(self) -> pd.DataFrame:
        return self.prices[["item_id", "wm_yr_wk", "sell_price"]].copy()

    def _setup_sales(self) -> pd.DataFrame:
        sales = self.sales.copy()
        sales["id"] = self.clean_ids(sales, "id")
        sales = utils.reshape_sales_df(sales=sales)
        return sales.rename(columns={"id": "item_id"})

    def construct(self) -> pd.DataFrame:
        sales = self._setup_sales()
        cal = self._setup_calendar()
        prices = self._setup_prices()

        df = (
            sales
            .merge(cal, on="d", how="left", validate="m:1")
            .merge(prices, on=["item_id", "wm_yr_wk"], how="left", validate="m:1")
        )

        df = df.sort_values(["item_id", "date"]).reset_index(drop=True)
        df["item_id"] = df["item_id"].astype("category")
        df["sell_price"] = df["sell_price"].astype("float32")
        return df