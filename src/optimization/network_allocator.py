"""Hub-to-outstation serviceable pooling and redistribution recommendations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _coalesce_col(df: pd.DataFrame, col: str, default: Any) -> pd.Series:
    """Return `col` if present, else coalesce `*_ctrl`/`*_y`/`*_x`, else default."""
    if col in df.columns:
        return df[col]
    for candidate in (f"{col}_ctrl", f"{col}_y", f"{col}_x"):
        if candidate in df.columns:
            return df[candidate]
    return pd.Series(default, index=df.index)


def recommend_network_transfers(
    parts_df: pd.DataFrame,
    locations_df: pd.DataFrame,
    stock_snapshot_df: pd.DataFrame,
    forecasts_df: pd.DataFrame | None = None,
    inventory_controls_df: pd.DataFrame | None = None,
    rotable_float_df: pd.DataFrame | None = None,
    planning_cfg: dict[str, Any] | None = None,
    forecast_col: str = "ml_fcst",
    hub_id: str = "HUB-MAIN",
    hub_min_reserve_ratio: float = 0.65,
) -> pd.DataFrame:
    """Recommend hub-to-outstation transfers for float-deficit or below-ROP outstation lines.

    Respects a hub reserve floor (`hub_min_reserve_ratio` against total hub float or
    ROP) and incorporates negative cycle-count shrinkage when `inventory_controls_df`
    is provided.
    """
    planning_cfg = planning_cfg or {}
    rotable_cfg = planning_cfg.get("rotable_rules", {})
    min_float_ratio = float(rotable_cfg.get("min_serviceable_float_ratio", 0.65))

    snap = stock_snapshot_df.copy()
    snap["snapshot_date"] = pd.to_datetime(snap["snapshot_date"])
    latest_dt = snap["snapshot_date"].max()
    latest = snap[snap["snapshot_date"] == latest_dt].copy()

    # Optional reconciled shrinkage & ROP from inventory_controls_latest.parquet
    if inventory_controls_df is not None and not inventory_controls_df.empty:
        ctrl_cols = [
            c
            for c in [
                "loc_id",
                "part_id",
                "reorder_point_units",
                "safety_stock_units",
                "count_variance_qty",
                "critical_discrepancy_flag",
            ]
            if c in inventory_controls_df.columns
        ]
        ctrl_sub = inventory_controls_df[ctrl_cols].drop_duplicates(["loc_id", "part_id"])
        latest = latest.merge(
            ctrl_sub,
            on=["loc_id", "part_id"],
            how="left",
            suffixes=("", "_ctrl"),
        )
        if "count_variance_qty_ctrl" in latest.columns:
            latest["count_variance_qty"] = latest["count_variance_qty_ctrl"].fillna(
                latest.get("count_variance_qty", 0)
            )
        if "critical_discrepancy_flag_ctrl" in latest.columns:
            latest["critical_discrepancy_flag"] = (
                latest["critical_discrepancy_flag_ctrl"]
                .fillna(latest.get("critical_discrepancy_flag", False))
                .astype(bool)
            )

    latest["reorder_point_units"] = _coalesce_col(latest, "reorder_point_units", 3).fillna(3).astype(int)
    latest["safety_stock_units"] = _coalesce_col(latest, "safety_stock_units", 1).fillna(1).astype(int)
    latest["count_variance_qty"] = _coalesce_col(latest, "count_variance_qty", 0).fillna(0).astype(int)
    latest["critical_discrepancy_flag"] = (
        _coalesce_col(latest, "critical_discrepancy_flag", False).fillna(False).astype(bool)
    )
    drop_helpers = [
        c
        for c in latest.columns
        if c.endswith("_ctrl") or c.endswith("_x") or c.endswith("_y")
    ]
    if drop_helpers:
        latest = latest.drop(columns=drop_helpers)

    # Effective serviceable stock accounts for negative cycle-count shrinkage
    shrinkage_adj = np.where(latest["count_variance_qty"] < 0, latest["count_variance_qty"], 0)
    latest["effective_svc_qty"] = np.maximum(
        latest["on_hand_svc"].astype(int) + shrinkage_adj - latest["reserved_maint"].astype(int),
        0,
    )
    latest["total_float"] = (
        latest["on_hand_svc"] + latest["on_hand_unsvc"] + latest["in_repair"] + latest["in_transit_po"]
    ).astype(int)
    latest["float_ratio"] = np.where(
        latest["total_float"] > 0,
        latest["on_hand_svc"] / latest["total_float"],
        0.0,
    )

    # Optional demand urgency
    if forecasts_df is not None and not forecasts_df.empty:
        chosen_col = forecast_col if forecast_col in forecasts_df.columns else "ensemble_fcst"
        fcst_rate = (
            forecasts_df.groupby(["part_id", "loc_id"], as_index=False)
            .agg(fcst_weekly_demand=(chosen_col, "mean"))
        )
        latest = latest.merge(fcst_rate, on=["part_id", "loc_id"], how="left")
    else:
        latest["fcst_weekly_demand"] = 0.0
    latest["fcst_weekly_demand"] = latest["fcst_weekly_demand"].fillna(0.0)

    part_cols = [
        c
        for c in [
            "part_id",
            "part_number",
            "part_class",
            "criticality_tier",
            "unit_cost_usd",
            "transfer_cost_usd",
        ]
        if c in parts_df.columns
    ]
    latest = latest.merge(
        parts_df[part_cols].drop_duplicates("part_id"),
        on="part_id",
        how="left",
        suffixes=("", "_part"),
    )
    if "transfer_cost_usd" not in latest.columns:
        latest["transfer_cost_usd"] = np.clip(latest["unit_cost_usd"].astype(float) * 0.03, 25.0, 750.0)

    loc_map = locations_df[["loc_id", "loc_type"]].drop_duplicates("loc_id")
    latest = latest.merge(loc_map, on="loc_id", how="left", suffixes=("", "_loc"))

    hub_rows = latest[latest["loc_id"] == hub_id].set_index("part_id")
    out_rows = latest[latest["loc_id"] != hub_id].copy()

    # Track remaining hub donor balance across sequential outstation allocations
    hub_donor_remaining: dict[str, int] = {}
    for part_id, h_row in hub_rows.iterrows():
        hub_svc = int(h_row["effective_svc_qty"])
        hub_float = int(h_row["total_float"])
        hub_rop = int(h_row["reorder_point_units"])
        reserve_floor = max(int(np.ceil(hub_float * hub_min_reserve_ratio)), hub_rop)
        hub_donor_remaining[str(part_id)] = max(hub_svc - reserve_floor, 0)

    # Prioritize outstations with overdue repairs or lowest float ratio first
    overdue_lookup: dict[tuple[str, str], int] = {}
    if rotable_float_df is not None and not rotable_float_df.empty and "overdue_repair_orders" in rotable_float_df.columns:
        overdue_lookup = {
            (str(r["loc_id"]), str(r["part_id"])): int(r["overdue_repair_orders"])
            for _, r in rotable_float_df.iterrows()
        }

    out_rows["overdue_repairs"] = [
        overdue_lookup.get((str(r["loc_id"]), str(r["part_id"])), 0)
        for _, r in out_rows.iterrows()
    ]
    out_rows = out_rows.sort_values(
        ["overdue_repairs", "float_ratio", "fcst_weekly_demand"],
        ascending=[False, True, False],
    )

    recommendations: list[dict[str, Any]] = []
    for _, row in out_rows.iterrows():
        part_id = str(row["part_id"])
        loc_id = str(row["loc_id"])
        donor_avail = hub_donor_remaining.get(part_id, 0)
        if donor_avail <= 0:
            continue

        target_float_qty = int(np.ceil(float(row["total_float"]) * min_float_ratio))
        float_gap = max(target_float_qty - int(row["on_hand_svc"]), 0)
        rop_gap = max(int(row["reorder_point_units"]) - int(row["effective_svc_qty"]), 0)
        need_qty = max(float_gap, rop_gap)
        if need_qty <= 0:
            continue

        transfer_qty = min(need_qty, donor_avail)
        hub_donor_remaining[part_id] = donor_avail - transfer_qty

        unit_cost = float(row["unit_cost_usd"])
        xfer_cost = float(row["transfer_cost_usd"]) * transfer_qty
        priority = "P1-AOG/Overdue" if int(row["overdue_repairs"]) > 0 else "P2-Float-Balance"

        recommendations.append(
            {
                "source_loc_id": hub_id,
                "target_loc_id": loc_id,
                "part_id": part_id,
                "part_number": row["part_number"],
                "part_class": row["part_class"],
                "criticality_tier": row["criticality_tier"],
                "priority": priority,
                "target_float_ratio_before": round(float(row["float_ratio"]), 3),
                "overdue_repairs_at_target": int(row["overdue_repairs"]),
                "audit_hold_flag": bool(row["critical_discrepancy_flag"]),
                "transfer_qty": int(transfer_qty),
                "estimated_transfer_cost_usd": round(xfer_cost, 2),
                "protected_stock_value_usd": round(transfer_qty * unit_cost, 2),
            }
        )

    cols = [
        "source_loc_id",
        "target_loc_id",
        "part_id",
        "part_number",
        "part_class",
        "criticality_tier",
        "priority",
        "target_float_ratio_before",
        "overdue_repairs_at_target",
        "audit_hold_flag",
        "transfer_qty",
        "estimated_transfer_cost_usd",
        "protected_stock_value_usd",
    ]
    if not recommendations:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(recommendations)[cols].reset_index(drop=True)
