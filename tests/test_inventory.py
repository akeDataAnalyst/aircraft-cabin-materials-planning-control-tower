"""Unit tests for inventory_controls.py and rotable_float.py using demand_forecasts_13w.parquet."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest
import yaml

from src.data_generation.generate_cabin_data import generate_all_tables
from src.data_processing.validate_and_clean import clean_tables
from src.forecasting.demand_forecaster import generate_forecasts
from src.inventory.inventory_controls import compute_inventory_controls
from src.rotables.rotable_float import compute_rotable_float_health


def _load_configs() -> tuple[dict, dict, dict]:
    root = Path(__file__).resolve().parents[1]
    cfg_dir = root / "config"
    with (cfg_dir / "planning_parameters.yaml").open("r", encoding="utf-8") as f1:
        planning_cfg = yaml.safe_load(f1)
    with (cfg_dir / "inventory_policies.yaml").open("r", encoding="utf-8") as f2:
        inventory_cfg = yaml.safe_load(f2)
    with (cfg_dir / "locations.yaml").open("r", encoding="utf-8") as f3:
        locations_cfg = yaml.safe_load(f3)
    return planning_cfg, inventory_cfg, locations_cfg


def _get_forecasts_df(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    root = Path(__file__).resolve().parents[1]
    fcst_path = root / "data" / "processed" / "demand_forecasts_13w.parquet"
    if fcst_path.exists():
        return pd.read_parquet(fcst_path, engine="pyarrow")
    return generate_forecasts(
        usage_df=tables["usage_and_events"],
        fleet_df=tables["fleet_maintenance_schedule"],
        parts_df=tables["parts_master"],
        horizon_weeks=13,
    )


def test_compute_inventory_controls_outputs_and_invariants() -> None:
    planning_cfg, inventory_cfg, locations_cfg = _load_configs()
    raw_tables = generate_all_tables(planning_cfg, inventory_cfg, locations_cfg)
    tables = clean_tables(raw_tables)
    forecasts_df = _get_forecasts_df(tables)

    inv_df = compute_inventory_controls(
        parts_df=tables["parts_master"],
        locations_df=tables["locations"],
        stock_snapshot_df=tables["stock_snapshot"],
        forecasts_df=forecasts_df,
        orders_df=tables["purchase_and_repair_orders"],
        planning_cfg=planning_cfg,
        inventory_cfg=inventory_cfg,
        forecast_col="ml_fcst",
    )

    assert not inv_df.empty
    assert (inv_df["safety_stock_units"] >= 1).all()
    assert (inv_df["eoq_units"] >= 1).all()
    assert (inv_df["reorder_point_units"] >= inv_df["safety_stock_units"]).all()
    assert (inv_df["moc_total_months"] >= 0).all()
    assert (inv_df["estimated_buyback_recovery_usd"] >= 0).all()


def test_compute_rotable_float_health_metrics() -> None:
    planning_cfg, inventory_cfg, locations_cfg = _load_configs()
    raw_tables = generate_all_tables(planning_cfg, inventory_cfg, locations_cfg)
    tables = clean_tables(raw_tables)
    forecasts_df = _get_forecasts_df(tables)

    rot_df = compute_rotable_float_health(
        parts_df=tables["parts_master"],
        locations_df=tables["locations"],
        stock_snapshot_df=tables["stock_snapshot"],
        forecasts_df=forecasts_df,
        orders_df=tables["purchase_and_repair_orders"],
        planning_cfg=planning_cfg,
        forecast_col="ml_fcst",
    )

    assert not rot_df.empty
    assert set(rot_df["part_class"]).issubset({"rotable", "bfe_ife"})
    assert (rot_df["serviceable_float_ratio"].between(0.0, 1.0)).all()
    assert (rot_df["total_rotable_float"] >= rot_df["on_hand_svc"]).all()


@pytest.mark.parametrize("col", ["ml_fcst", "ensemble_fcst"])
def test_forecast_column_selection(col: str) -> None:
    planning_cfg, inventory_cfg, locations_cfg = _load_configs()
    raw_tables = generate_all_tables(planning_cfg, inventory_cfg, locations_cfg)
    tables = clean_tables(raw_tables)
    forecasts_df = _get_forecasts_df(tables)

    inv_df = compute_inventory_controls(
        parts_df=tables["parts_master"],
        locations_df=tables["locations"],
        stock_snapshot_df=tables["stock_snapshot"],
        forecasts_df=forecasts_df,
        planning_cfg=planning_cfg,
        inventory_cfg=inventory_cfg,
        forecast_col=col,
    )
    assert (inv_df["forecast_model_used"] == col).all()