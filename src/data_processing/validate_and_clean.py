"""Data quality validation and cleaning routines for cabin MRO planning tables."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass
class ValidationReport:
    is_valid: bool
    errors: list[str]
    warnings: list[str]
    metrics: dict[str, Any]


VALID_PART_CLASSES = {"rotable", "bfe_ife", "expendable", "consumable"}
VALID_EVENT_TYPES = {"routine_line", "heavy_check", "retrofit_mod", "aog_event", "cabin_damage"}
VALID_ORDER_TYPES = {"purchase_order", "repair_order"}
VALID_ORDER_STATUSES = {"open", "partial", "overdue", "closed"}


def validate_tables(tables: dict[str, pd.DataFrame]) -> ValidationReport:
    errors: list[str] = []
    warnings: list[str] = []
    metrics: dict[str, Any] = {}

    required_keys = {
        "parts_master",
        "locations",
        "fleet_maintenance_schedule",
        "usage_and_events",
        "stock_snapshot",
        "purchase_and_repair_orders",
    }
    missing_keys = sorted(required_keys - set(tables.keys()))
    if missing_keys:
        errors.append(f"Missing required tables: {missing_keys}")
        return ValidationReport(is_valid=False, errors=errors, warnings=warnings, metrics=metrics)

    parts_df = tables["parts_master"]
    locs_df = tables["locations"]
    fleet_df = tables["fleet_maintenance_schedule"]
    usage_df = tables["usage_and_events"]
    snap_df = tables["stock_snapshot"]
    orders_df = tables["purchase_and_repair_orders"]

    # Primary key & domain checks on master tables
    if parts_df["part_id"].duplicated().any():
        errors.append("Duplicate part_id found in parts_master.")
    if locs_df["loc_id"].duplicated().any():
        errors.append("Duplicate loc_id found in locations.")

    invalid_classes = set(parts_df["part_class"].dropna()) - VALID_PART_CLASSES
    if invalid_classes:
        errors.append(f"Invalid part_class values: {sorted(invalid_classes)}")

    if (parts_df["unit_cost_usd"] <= 0).any():
        errors.append("Non-positive unit_cost_usd found in parts_master.")
    if (parts_df["vendor_lead_days"] < 0).any() or (parts_df["repair_tat_days"] < 0).any():
        errors.append("Negative vendor_lead_days or repair_tat_days found in parts_master.")

    # Usage & events checks
    if usage_df["event_id"].duplicated().any():
        errors.append("Duplicate event_id found in usage_and_events.")
    if (usage_df["demand_qty"] < 0).any():
        errors.append("Negative demand_qty found in usage_and_events.")

    invalid_events = set(usage_df["event_type"].dropna()) - VALID_EVENT_TYPES
    if invalid_events:
        errors.append(f"Invalid event_type values: {sorted(invalid_events)}")

    orphan_usage_parts = set(usage_df["part_id"]) - set(parts_df["part_id"])
    orphan_usage_locs = set(usage_df["loc_id"]) - set(locs_df["loc_id"])
    if orphan_usage_parts:
        errors.append(f"Orphan part_id in usage_and_events: {sorted(orphan_usage_parts)}")
    if orphan_usage_locs:
        errors.append(f"Orphan loc_id in usage_and_events: {sorted(orphan_usage_locs)}")

    # Stock snapshot checks
    snap_pk_dupes = snap_df.duplicated(subset=["snapshot_date", "part_id", "loc_id"]).sum()
    if snap_pk_dupes > 0:
        errors.append(f"Found {snap_pk_dupes} duplicate (snapshot_date, part_id, loc_id) rows in stock_snapshot.")

    non_neg_cols = [
        "on_hand_svc",
        "on_hand_unsvc",
        "in_transit_po",
        "in_repair",
        "reserved_maint",
        "book_qty",
        "counted_qty",
    ]
    for col in non_neg_cols:
        if (snap_df[col] < 0).any():
            errors.append(f"Negative values in stock_snapshot.{col}")

    # Orders checks
    if orders_df["order_id"].duplicated().any():
        errors.append("Duplicate order_id found in purchase_and_repair_orders.")
    if (orders_df["order_qty"] <= 0).any():
        errors.append("Non-positive order_qty found in purchase_and_repair_orders.")

    invalid_order_types = set(orders_df["order_type"].dropna()) - VALID_ORDER_TYPES
    if invalid_order_types:
        errors.append(f"Invalid order_type values: {sorted(invalid_order_types)}")

    invalid_statuses = set(orders_df["status"].dropna()) - VALID_ORDER_STATUSES
    if invalid_statuses:
        errors.append(f"Invalid order_status values: {sorted(invalid_statuses)}")

    # Fleet schedule PK check
    fleet_pk_dupes = fleet_df.duplicated(subset=["week_start_date", "loc_id"]).sum()
    if fleet_pk_dupes > 0:
        errors.append(f"Found {fleet_pk_dupes} duplicate (week_start_date, loc_id) rows in fleet_maintenance_schedule.")

    # Informative warnings for simulated anomalies
    anomaly_count = int(usage_df["data_anomaly_flag"].notna().sum()) if "data_anomaly_flag" in usage_df.columns else 0
    variance_count = int((snap_df["counted_qty"] != snap_df["book_qty"]).sum())
    overdue_orders = int((orders_df["status"] == "overdue").sum())

    if anomaly_count > 0:
        warnings.append(f"Detected {anomaly_count} flagged usage/price anomaly rows requiring QA review.")
    if variance_count > 0:
        warnings.append(f"Detected {variance_count} stock snapshot rows with cycle-count variance.")
    if overdue_orders > 0:
        warnings.append(f"Detected {overdue_orders} overdue PO/repair orders.")

    metrics = {
        "rows_parts_master": int(len(parts_df)),
        "rows_locations": int(len(locs_df)),
        "rows_fleet_schedule": int(len(fleet_df)),
        "rows_usage_and_events": int(len(usage_df)),
        "rows_stock_snapshot": int(len(snap_df)),
        "rows_orders": int(len(orders_df)),
        "usage_anomaly_rows": anomaly_count,
        "cycle_count_variance_rows": variance_count,
        "overdue_orders": overdue_orders,
    }

    return ValidationReport(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        metrics=metrics,
    )


def clean_tables(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Return a cleaned copy of tables without mutating inputs."""
    cleaned: dict[str, pd.DataFrame] = {}

    parts = tables["parts_master"].copy()
    parts = parts.drop_duplicates(subset=["part_id"]).reset_index(drop=True)
    parts["unit_cost_usd"] = parts["unit_cost_usd"].clip(lower=0.01)
    cleaned["parts_master"] = parts

    locs = tables["locations"].copy()
    locs = locs.drop_duplicates(subset=["loc_id"]).reset_index(drop=True)
    cleaned["locations"] = locs

    fleet = tables["fleet_maintenance_schedule"].copy()
    fleet["week_start_date"] = pd.to_datetime(fleet["week_start_date"]).dt.date
    fleet = fleet.drop_duplicates(subset=["week_start_date", "loc_id"]).reset_index(drop=True)
    cleaned["fleet_maintenance_schedule"] = fleet

    usage = tables["usage_and_events"].copy()
    usage["week_start_date"] = pd.to_datetime(usage["week_start_date"]).dt.date
    usage = usage.drop_duplicates(subset=["event_id"]).reset_index(drop=True)
    usage["demand_qty"] = usage["demand_qty"].clip(lower=0).astype(int)

    # Replace extreme observed price glitches with master unit cost
    price_map = parts.set_index("part_id")["unit_cost_usd"]
    master_price = usage["part_id"].map(price_map)
    ratio = usage["unit_price_observed_usd"] / master_price.replace(0, pd.NA)
    glitch_mask = (ratio < 0.25) | (ratio > 3.0)
    usage["raw_unit_price_usd"] = usage["unit_price_observed_usd"]
    usage["price_glitch_corrected"] = glitch_mask.fillna(False)
    usage.loc[glitch_mask.fillna(False), "unit_price_observed_usd"] = master_price[glitch_mask.fillna(False)]
    cleaned["usage_and_events"] = usage

    snap = tables["stock_snapshot"].copy()
    snap["snapshot_date"] = pd.to_datetime(snap["snapshot_date"]).dt.date
    snap = snap.drop_duplicates(subset=["snapshot_date", "part_id", "loc_id"]).reset_index(drop=True)
    for col in [
        "on_hand_svc",
        "on_hand_unsvc",
        "in_transit_po",
        "in_repair",
        "reserved_maint",
        "book_qty",
        "counted_qty",
    ]:
        snap[col] = snap[col].clip(lower=0).astype(int)
    snap["count_variance_qty"] = snap["counted_qty"] - snap["book_qty"]
    snap["abs_count_variance_qty"] = snap["count_variance_qty"].abs()
    cleaned["stock_snapshot"] = snap

    orders = tables["purchase_and_repair_orders"].copy()
    orders["order_date"] = pd.to_datetime(orders["order_date"]).dt.date
    orders["promised_date"] = pd.to_datetime(orders["promised_date"]).dt.date
    orders["actual_receipt_date"] = pd.to_datetime(orders["actual_receipt_date"]).dt.date
    orders = orders.drop_duplicates(subset=["order_id"]).reset_index(drop=True)
    orders["order_qty"] = orders["order_qty"].clip(lower=1).astype(int)
    cleaned["purchase_and_repair_orders"] = orders

    return cleaned
