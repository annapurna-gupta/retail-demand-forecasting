"""Shared configuration and path utilities."""

from pathlib import Path
from typing import Any
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and validate the active product_type."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    product_type = config.get("product_type")
    if product_type not in ("general", "fmcg"):
        raise ValueError(
            f"Invalid product_type '{product_type}' in {path}. Expected 'general' or 'fmcg'."
        )
    return config


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to the project root if not already absolute."""
    path = Path(relative_or_abs)
    return path if path.is_absolute() else PROJECT_ROOT / path
