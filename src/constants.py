from pathlib import Path

PROJECT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
DATA_DIR = PROJECT_ROOT / "data"

CSV_FILES = {
    "calendar": DATA_DIR / "calendar_afcs2026.csv",
    "prices": DATA_DIR / "sell_prices_afcs2026.csv",
    "train": DATA_DIR / "sales_train_validation_afcs2026.csv",
    "test_validation": DATA_DIR / "sales_test_validation_afcs2026.csv",
    "test_evaluation": DATA_DIR / "sales_test_evaluation_afcs_2026.csv",
    "sample_submission": DATA_DIR / "sample_submission_afcs2026.csv",
}