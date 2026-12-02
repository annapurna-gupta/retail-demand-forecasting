"""Mode B (FMCG) placeholder module — implemented in later phases."""

from typing import Any
import pandas as pd


def load_data(config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Load FMCG datasets (implemented in Mode B phase)."""
    raise NotImplementedError("FMCG data loading is scheduled for a later phase.")


def build_extra_features(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Build FMCG-specific features (implemented in Mode B phase)."""
    raise NotImplementedError("FMCG extra features are scheduled for a later phase.")


def make_labels(df: pd.DataFrame, config: dict[str, Any]) -> pd.Series:
    """Create FMCG expiry/risk labels (implemented in Mode B phase)."""
    raise NotImplementedError("FMCG label generation is scheduled for a later phase.")


def get_metrics(config: dict[str, Any]) -> dict[str, list[str]]:
    """Return evaluation metric names for Mode B."""
    return {
        "forecast": ["mae", "rmse", "wape", "bias"],
        "classification": ["macro_f1", "precision_per_class", "recall_per_class"],
    }
