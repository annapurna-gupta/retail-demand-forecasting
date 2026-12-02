"""Tests for Phase 0 (setup/config/mode dispatch) and Phase 1 (Olist data understanding)."""

import pandas as pd
import pytest

from src.modes import general
from src.pipeline import get_mode_module
from src.utils import load_config


def test_config_loads_and_has_expected_structure():
    config = load_config()
    assert config["product_type"] in ("general", "fmcg")
    for section in ("forecast", "simulation", "split", "general", "fmcg"):
        assert section in config
    assert config["simulation"]["uses_sentiment"] is False
    assert config["split"]["gap_weeks"] >= 8


def test_mode_modules_expose_four_function_interface():
    config = load_config()
    for mode_name in ("general", "fmcg"):
        cfg = {**config, "product_type": mode_name}
        mod = get_mode_module(cfg)
        for fn_name in ("load_data", "build_extra_features", "make_labels", "get_metrics"):
            assert callable(getattr(mod, fn_name)), f"{mode_name} missing {fn_name}"


def test_load_data_raises_helpful_error_when_missing(tmp_path):
    config = load_config()
    config["general"]["raw_dir"] = str(tmp_path)
    with pytest.raises(FileNotFoundError, match="kaggle.com/datasets/olistbr/brazilian-ecommerce"):
        general.load_data(config)


def test_summarize_tables_reports_counts_and_dates():
    orders = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o2"],
            "order_purchase_timestamp": pd.to_datetime(
                ["2018-01-01", "2018-01-15", "2018-01-15"]
            ),
        }
    )
    products = pd.DataFrame(
        {
            "product_id": ["p1", "p2"],
            "product_category_name": ["beleza_saude", None],
        }
    )
    summary = general.summarize_tables({"orders": orders, "products": products})
    orders_row = summary[summary["table"] == "orders"].iloc[0]
    products_row = summary[summary["table"] == "products"].iloc[0]

    assert orders_row["rows"] == 3
    assert orders_row["duplicate_rows"] == 1
    assert orders_row["date_min"] == "2018-01-01"
    assert orders_row["date_max"] == "2018-01-15"
    assert products_row["missing_cells"] == 1


def test_select_products_excludes_cancelled_and_applies_thresholds():
    config = load_config()
    config["general"]["product_selection"] = {
        "level": "product_id",
        "min_active_weeks": 3,
        "min_total_sales": 4,
        "top_n_products": 10,
    }

    # Product A: 4 delivered orders across 4 distinct weeks -> should be selected
    # Product B: 4 orders, but 2 are canceled -> only 2 delivered -> should be dropped
    # Product C: 5 delivered orders in 1 week -> active_weeks=1 < 3 -> should be dropped
    orders = pd.DataFrame(
        {
            "order_id": [f"o{i}" for i in range(1, 14)],
            "order_status": (
                ["delivered"] * 4
                + ["delivered", "delivered", "canceled", "unavailable"]
                + ["delivered"] * 5
            ),
            "order_purchase_timestamp": pd.to_datetime(
                [
                    "2018-01-01", "2018-01-08", "2018-01-15", "2018-01-22",
                    "2018-01-01", "2018-01-08", "2018-01-15", "2018-01-22",
                    "2018-02-05", "2018-02-05", "2018-02-05", "2018-02-05", "2018-02-05",
                ]
            ),
        }
    )
    order_items = pd.DataFrame(
        {
            "order_id": [f"o{i}" for i in range(1, 14)],
            "product_id": ["A"] * 4 + ["B"] * 4 + ["C"] * 5,
            "price": [10.0] * 13,
        }
    )
    products = pd.DataFrame(
        {
            "product_id": ["A", "B", "C"],
            "product_category_name": ["cat1", "cat1", "cat2"],
        }
    )

    selected = general.select_products(orders, order_items, products, config)
    assert list(selected["product_id"]) == ["A"]
    assert selected.iloc[0]["total_sales"] == 4
    assert selected.iloc[0]["active_weeks"] == 4
