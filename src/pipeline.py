"""Main pipeline dispatcher that selects the active mode from config.yaml."""

import importlib
from typing import Any

from src.utils import load_config


def get_mode_module(config: dict[str, Any]):
    """Import and return the mode module ('src.modes.general' or 'src.modes.fmcg')."""
    product_type = config["product_type"]
    return importlib.import_module(f"src.modes.{product_type}")


def run_data_inspection(config_path: str | None = None) -> dict[str, Any]:
    """Load configuration, dispatch to the active mode, and inspect raw data."""
    config = load_config(config_path)
    mode = get_mode_module(config)
    tables = mode.load_data(config)
    return tables


if __name__ == "__main__":
    run_data_inspection()
