"""Unit tests for supplier_scorecard.py, network_allocator.py, and action_ranker.py."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest
import yaml

from src.data_generation.generate_cabin_data import generate_all_tables
from src.data_processing.validate_and_clean import clean_tables
from src.forecasting.demand_forecaster import generate_forecasts
from src.inventory.inventory_controls import compute_inventory_controls
from src.optimization.network_allocator import recommend_network_transfers
from src.provisioning.retrofit_provisioning import compute_retrofit_provisioning
from src.recommendations.action_ranker import build_ranked_action_queue
from src.rotables.rotable_float import compute_rotable_float_health
from src.suppliers.supplier_scorecard import compute_supplier_scorecard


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


def _load_or_build_context() -> dict[str, object]:
    root = Path(__file__).resolve().parents[1]
    processed = root / "data" / "processed"
    planning_cfg, inventory_cfg, locations_cfg = _load_configs()

    raw_tables = generate_all_tables(planning_cfg, inventory_cfg, locations_cfg)
    tables = clean_tables(raw_tables)

    fcst_path = processed / "demand_forecasts_13w.parquet"
    forecasts_df = (
        pd.read_parquet(fcst_path, engine="pyarrow")
        if fcst_path.exists()
        else generate_forecasts(
            usage_df=tables["usage_and_events"],
            fleet_df=tables["fleet_maintenance_schedule"],
            parts_df=tables["parts_master"],
            horizon_weeks=13,
        )
    )

    inv_path = processed / "inventory_controls_latest.parquet"
    inv_df = (
        pd.read_parquet(inv_path, engine="pyarrow")
        if inv_path.exists()
        else compute_inventory_controls(
            parts_df=tables["parts_master"],
            locations_df=tables["locations"],
            stock_snapshot_df=tables["stock_snapshot"],
            forecasts_df=forecasts_df,
            orders_df=tables["purchase_and_repair_orders"],
            planning_cfg=planning_cfg,
            inventory_cfg=inventory_cfg,
            forecast_col="ml_fcst",
        )
    )

    rot_path = processed / "rotable_float_health.parquet"
    rot_df = (
        pd.read_parquet(rot_path, engine="pyarrow")
        if rot_path.exists()
        else compute_rotable_float_health(
            parts_df=tables["parts_master"],
            locations_df=tables["locations"],
            stock_snapshot_df=tables["stock_snapshot"],
            forecasts_df=forecasts_df,
            orders_df=tables["purchase_and_repair_orders"],
            planning_cfg=planning_cfg,
            forecast_col="ml_fcst",
        )
    )

    prov_path = processed / "retrofit_provisioning_plan.parquet"
    prov_df = (
        pd.read_parquet(prov_path, engine="pyarrow")
        if prov_path.exists()
        else compute_retrofit_provisioning(
            parts_df=tables["parts_master"],
            locations_df=tables["locations"],
            fleet_schedule_df=tables["fleet_maintenance_schedule"],
            stock_snapshot_df=tables["stock_snapshot"],
            planning_cfg=planning_cfg,
            inventory_cfg=inventory_cfg,
        )
    )

    return {
        "planning_cfg": planning_cfg,
        "tables": tables,
        "forecasts_df": forecasts_df,
        "inv_df": inv_df,
        "rot_df": rot_df,
        "prov_df": prov_df,
    }


def test_compute_supplier_scorecard_schema_and_bounds() -> None:
    ctx = _load_or_build_context()
    tables = ctx["tables"]
    planning_cfg = ctx["planning_cfg"]

    scorecard = compute_supplier_scorecard(
        orders_df=tables["purchase_and_repair_orders"],
        parts_df=tables["parts_master"],
        planning_cfg=planning_cfg,
    )

    assert not scorecard.empty
    expected_cols = {
        "vendor_id",
        "order_type",
        "total_orders",
        "overdue_rate",
        "otd_grace_rate",
        "avg_slip_days",
        "sla_score",
        "sla_tier",
    }
    assert expected_cols.issubset(scorecard.columns)
    assert (scorecard["sla_score"].between(0.0, 100.0)).all()
    assert (scorecard["otd_grace_rate"].between(0.0, 1.0)).all()
    assert set(scorecard["sla_tier"]).issubset(
        {"Tier-1 Strategic", "Tier-2 Watchlist", "Tier-3 Escalate"}
    )
    assert scorecard["sla_score"].is_monotonic_increasing


def test_compute_supplier_scorecard_empty_input() -> None:
    empty_df = compute_supplier_scorecard(pd.DataFrame())
    assert empty_df.empty


def test_recommend_network_transfers_hub_donor_and_invariants() -> None:
    ctx = _load_or_build_context()
    tables = ctx["tables"]

    transfers = recommend_network_transfers(
        parts_df=tables["parts_master"],
        locations_df=tables["locations"],
        stock_snapshot_df=tables["stock_snapshot"],
        forecasts_df=ctx["forecasts_df"],
        inventory_controls_df=ctx["inv_df"],
        rotable_float_df=ctx["rot_df"],
        planning_cfg=ctx["planning_cfg"],
        forecast_col="ml_fcst",
        hub_id="HUB-MAIN",
        hub_min_reserve_ratio=0.65,
    )

    assert not transfers.empty
    assert (transfers["source_loc_id"] == "HUB-MAIN").all()
    assert (transfers["target_loc_id"] != "HUB-MAIN").all()
    assert (transfers["transfer_qty"] > 0).all()
    assert (transfers["estimated_transfer_cost_usd"] >= 0).all()
    assert (transfers["protected_stock_value_usd"] >= 0).all()

    # Donor cap check: no single part can be transferred out beyond HUB-MAIN serviceable stock
    snap = tables["stock_snapshot"].copy()
    snap["snapshot_date"] = pd.to_datetime(snap["snapshot_date"])
    latest_hub = snap[
        (snap["snapshot_date"] == snap["snapshot_date"].max())
        & (snap["loc_id"] == "HUB-MAIN")
    ].set_index("part_id")

    for part_id, grp in transfers.groupby("part_id"):
        hub_svc = int(latest_hub.loc[part_id, "on_hand_svc"])
        assert int(grp["transfer_qty"].sum()) <= hub_svc


def test_recommend_network_transfers_strict_hub_reserve_reduces_volume() -> None:
    ctx = _load_or_build_context()
    tables = ctx["tables"]

    loose_xfer = recommend_network_transfers(
        parts_df=tables["parts_master"],
        locations_df=tables["locations"],
        stock_snapshot_df=tables["stock_snapshot"],
        forecasts_df=ctx["forecasts_df"],
        inventory_controls_df=ctx["inv_df"],
        rotable_float_df=ctx["rot_df"],
        planning_cfg=ctx["planning_cfg"],
        hub_min_reserve_ratio=0.30,
    )
    strict_xfer = recommend_network_transfers(
        parts_df=tables["parts_master"],
        locations_df=tables["locations"],
        stock_snapshot_df=tables["stock_snapshot"],
        forecasts_df=ctx["forecasts_df"],
        inventory_controls_df=ctx["inv_df"],
        rotable_float_df=ctx["rot_df"],
        planning_cfg=ctx["planning_cfg"],
        hub_min_reserve_ratio=0.90,
    )

    assert int(strict_xfer["transfer_qty"].sum()) <= int(loose_xfer["transfer_qty"].sum())


def test_build_ranked_action_queue_ordering_and_top_n() -> None:
    ctx = _load_or_build_context()
    tables = ctx["tables"]

    scorecard = compute_supplier_scorecard(
        orders_df=tables["purchase_and_repair_orders"],
        parts_df=tables["parts_master"],
        planning_cfg=ctx["planning_cfg"],
    )
    transfers = recommend_network_transfers(
        parts_df=tables["parts_master"],
        locations_df=tables["locations"],
        stock_snapshot_df=tables["stock_snapshot"],
        forecasts_df=ctx["forecasts_df"],
        inventory_controls_df=ctx["inv_df"],
        rotable_float_df=ctx["rot_df"],
        planning_cfg=ctx["planning_cfg"],
    )

    queue = build_ranked_action_queue(
        inventory_controls_df=ctx["inv_df"],
        rotable_float_df=ctx["rot_df"],
        transfers_df=transfers,
        provisioning_df=ctx["prov_df"],
        supplier_scorecard_df=scorecard,
        top_n=25,
    )

    assert not queue.empty
    assert len(queue) <= 25
    assert queue["priority_rank"].is_monotonic_increasing
    assert {"CYCLE_COUNT_AUDIT", "EXPEDITE_REPAIR", "HUB_TRANSFER"}.issubset(
        set(queue["action_type"])
    )


def test_build_ranked_action_queue_empty_inputs() -> None:
    queue = build_ranked_action_queue(top_n=10)
    assert queue.empty
    assert list(queue.columns) == [
        "action_type",
        "priority_rank",
        "loc_id",
        "part_id",
        "part_number",
        "vendor_id",
        "qty",
        "financial_impact_usd",
        "urgency_score",
        "rationale",
    ]
