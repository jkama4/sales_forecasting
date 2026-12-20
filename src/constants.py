from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # repo root (src/ is one level down)
DATA_DIR = PROJECT_ROOT / "data"

CSV_FILES = {
    "calendar": DATA_DIR / "calendar_afcs2026.csv",
    "prices": DATA_DIR / "sell_prices_afcs2026.csv",
    "train": DATA_DIR / "sales_train_validation_afcs2026.csv",
    "test_validation": DATA_DIR / "sales_test_validation_afcs2026.csv",
    "test_evaluation": DATA_DIR / "sales_test_evaluation_afcs_2026.csv",
    "sample_submission": DATA_DIR / "sample_submission_afcs2026.csv",
}

H = 28                              # forecast horizon in days
ORIGINS = [1829, 1857, 1885, 1913]  # last observed day of each cross-validation window
