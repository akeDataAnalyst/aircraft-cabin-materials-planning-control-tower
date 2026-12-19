"""Rotable float health, repair turnaround (TAT), overdue repair flags, and pooling diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_rotable_float_health(
    parts_df: pd.DataFrame,
    locations_df: pd.DataFrame,
    stock_snapshot_df: pd.DataFrame,
    forecasts_df: pd.DataFrame | None = None,
    orders_df: pd.DataFrame | None = None,
    planning_cfg: dict[str, Any] | None = None,
    forecast_col: str = "ml_fcst",
    as_of_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Monitor rotable float ratio, repair WIP, overdue repair orders, and outstation pooling flags."""
    planning_cfg = planning_cfg or {}
    rotable_cfg = planning_cfg.get("rotable_rules", {})

    target_tat_default = int(rotable_cfg.get("target_repair_tat_days", 21))
    grace_days = int(rotable_cfg.get("overdue_grace_days", 3))
    min_float_ratio = float(rotable_cfg.get("min_serviceable_float_ratio", 0.65))
    pooling_classes = set(rotable_cfg.get("pooling_eligible_classes", ["rotable", "bfe_ife"]))

    rot_parts = parts_df[parts_df["part_class"].isin(pooling_classes)].copy()
    if rot_parts.empty:
        return pd.DataFrame()

    snap = stock_snapshot_df.copy()
    snap["snapshot_date"] = pd.to_datetime(snap["snapshot_date"])
    latest_dt = snap["snapshot_date"].max()
    latest_snap = snap[snap["snapshot_date"] == latest_dt].copy()

    df = (
        latest_snap.merge(
            rot_parts[
                [
                    "part_id",
                    "part_number",
                    "description",
                    "cabin_zone",
                    "part_class",
                    "criticality_tier",
                    "unit_cost_usd",
                    "repair_cost_usd",
                    "repair_tat_days",
                ]
            ].drop_duplicates("part_id"),
            on="part_id",
            how="inner",
        )
        .merge(
            locations_df[["loc_id", "loc_type", "region", "service_tier"]].drop_duplicates("loc_id"),
            on="loc_id",
            how="left",
        )
    )

    # Optional demand rate from demand_forecasts_13w.parquet
    if forecasts_df is not None and not forecasts_df.empty:
        chosen_col = forecast_col if forecast_col in forecasts_df.columns else "ensemble_fcst"
        fcst_rate = (
            forecasts_df.groupby(["part_id", "loc_id"], as_index=False)
            .agg(fcst_weekly_demand=(chosen_col, "mean"))
        )
        df = df.merge(fcst_rate, on=["part_id", "loc_id"], how="left")
    else:
        df["fcst_weekly_demand"] = 0.0
    df["fcst_weekly_demand"] = df["fcst_weekly_demand"].fillna(0.0)

    # Repair orders summary (open/overdue counts & max days overdue)
    ref_date = pd.to_datetime(as_of_date) if as_of_date is not None else latest_dt
    rep_summary = pd.DataFrame(columns=["part_id", "loc_id", "open_repair_orders", "overdue_repair_orders", "max_days_overdue"])

    if orders_df is not None and not orders_df.empty:
        rep = orders_df[orders_df["order_type"] == "repair_order"].copy()
        if not rep.empty:
            rep["promised_dt"] = pd.to_datetime(rep["promised_date"])
            rep["actual_dt"] = pd.to_datetime(rep["actual_receipt_date"])
            open_mask = rep["status"].isin(["open", "overdue", "partial"])
            rep["days_overdue"] = np.where(
                open_mask,
                (ref_date - rep["promised_dt"]).dt.days - grace_days,
                (rep["actual_dt"] - rep["promised_dt"]).dt.days - grace_days,
            )
            rep["is_overdue_flag"] = (rep["status"] == "overdue") | (open_mask & (rep["days_overdue"] > 0))

            rep_summary = (
                rep.groupby(["part_id", "loc_id"], as_index=False)
                .agg(
                    open_repair_orders=("order_id", lambda s: int(open_mask.loc[s.index].sum())),
                    overdue_repair_orders=("is_overdue_flag", "sum"),
                    max_days_overdue=("days_overdue", lambda s: int(max(0.0, float(s.max())))),
                )
            )

    df = df.merge(rep_summary, on=["part_id", "loc_id"], how="left")
    for col in ["open_repair_orders", "overdue_repair_orders", "max_days_overdue"]:
        df[col] = df[col].fillna(0).astype(int)

    # Total rotable float & serviceable float ratio
    total_float = (df["on_hand_svc"] + df["on_hand_unsvc"] + df["in_repair"] + df["in_transit_po"]).astype(float)
    svc_ratio = np.where(total_float > 0, df["on_hand_svc"] / total_float, 0.0)

    # Weeks of serviceable cover against forecast
    svc_weeks_cover = np.where(
        df["fcst_weekly_demand"] > 0.01,
        df["on_hand_svc"] / df["fcst_weekly_demand"],
        99.0,
    )

    float_deficit_flag = svc_ratio < min_float_ratio
    pooling_candidate_flag = (
        (df["loc_type"] == "outstation")
        & (float_deficit_flag | (df["overdue_repair_orders"] > 0))
    )

    df["snapshot_date"] = latest_dt.date()
    df["target_repair_tat_days"] = df["repair_tat_days"].fillna(target_tat_default).astype(int)
    df["total_rotable_float"] = total_float.astype(int)
    df["serviceable_float_ratio"] = np.round(svc_ratio, 3)
    df["svc_weeks_cover"] = np.round(np.minimum(svc_weeks_cover, 99.0), 2)
    df["float_deficit_flag"] = float_deficit_flag
    df["pooling_candidate_flag"] = pooling_candidate_flag
    df["repair_wip_value_usd"] = np.round(df["in_repair"] * df["repair_cost_usd"].astype(float), 2)

    return df.sort_values(
        ["overdue_repair_orders", "float_deficit_flag", "repair_wip_value_usd"],
        ascending=[False, False, False],
    ).reset_index(drop=True)