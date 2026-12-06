
from pathlib import Path
import pandas as pd


# Project root: MacroOps-AI/
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Location of the frozen synthetic datasets
DATA_DIR = PROJECT_ROOT / "data" / "raw"


# All required datasets
REQUIRED_FILES = {
    "orders": "orders.csv",
    "stores": "stores.csv",
    "order_items": "order_items.csv",
    "inventory": "inventory.csv",
    "picking": "picking.csv",
    "packing": "packing.csv",
    "delivery_rider": "delivery_rider.csv",
    "rider_availability": "rider_availability.csv",
    "exceptions": "exceptions.csv",
    "sop_knowledge": "sop_knowledge.csv",
    "scenario_labels": "scenario_labels.csv",
}


def load_dataset(filename: str) -> pd.DataFrame:
    """Load one CSV dataset."""
    file_path = DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    return pd.read_csv(file_path)


def load_all_datasets() -> dict[str, pd.DataFrame]:
    """Load all required datasets and return them as a dictionary."""
    datasets = {}

    for dataset_name, filename in REQUIRED_FILES.items():
        datasets[dataset_name] = load_dataset(filename)

    return datasets


def validate_datasets(datasets: dict[str, pd.DataFrame]) -> None:
    """Perform basic structural validation."""
    missing = set(REQUIRED_FILES) - set(datasets)

    if missing:
        raise ValueError(f"Missing datasets: {sorted(missing)}")

    orders = datasets["orders"]

    if "order_id" not in orders.columns:
        raise ValueError("Orders dataset must contain order_id")

    if orders["order_id"].isna().any():
        raise ValueError("Orders dataset contains missing order_id values")
