import pandas as pd

from pathlib import Path, PosixPath

from typing import List, Dict

def setup_dataframes(csv_files: Dict[str, Path]) -> Dict[str, pd.DataFrame]:
    return {name: pd.read_csv(path) for name, path in csv_files.items()}