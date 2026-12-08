import pandas as pd

from pathlib import Path, PosixPath

from typing import List, Dict


def setup_dataframes(csv_files: Dict[str, Path]) -> Dict[str, pd.DataFrame]:
    return {name: pd.read_csv(path) for name, path in csv_files.items()}

def clean_ids(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df[col].apply(lambda s: s.removesuffix("_TX_3_validation"))

def reshape_sales_df(sales: pd.DataFrame) -> pd.DataFrame:
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    sales[day_cols] = sales[day_cols].astype("int16")
    long = sales.melt(id_vars="id", value_vars=day_cols,
        var_name="d", value_name="sales")
    long["d"] = long["d"].str[2:].astype("int16")
    return long