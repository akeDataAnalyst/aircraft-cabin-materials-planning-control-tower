"""Initial provisioning sizing for cabin retrofits and fleet modifications."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm


def compute_retrofit_provisioning(
    parts_df: pd.DataFrame,
    locations_df: pd.DataFrame,
    fleet_schedule_df: pd.DataFrame,
    stock_snapshot_df: pd.DataFrame | None = None,
    planning_cfg: dict[str, Any] | None = None,
    inventory_cfg: dict[str, Any] | None = None,
    infant_mortality_factor: float = 0.25,
    include_non_retrofit_eligible: bool = False,
) -> pd.DataFrame:
    """Size initial provisioning quantities for planned cabin retrofit aircraft.

    Combines planned retrofit aircraft counts, spare-per-aircraft coefficients,
    provisioning window horizon, vendor lead-time coverage, an infant-mortality
    uplift for newly retrofitted cabin/IFE hardware, and current serviceable +
    in-transit stock position (when a snapshot is supplied).
    """
    planning_cfg = planning_cfg or {}
    inventory_cfg = inventory_cfg or {}

    horizons_cfg = planning_cfg.get("horizons", {})
    service_cfg = planning_cfg.get("service_targets", {})
    ss_cfg = inventory_cfg.get("safety_stock_and_rop", {})

    prov_months = float(horizons_cfg.get("provisioning_window_months", 6))
    prov_weeks = max(1.0, prov_months * (30.4375 / 7.0))
    default_csl = float(service_cfg.get("default_cycle_service_level", 0.95))
    class_csl_map = service_cfg.get("part_class_service_level", {})
    z_cap = float(ss_cfg.get("z_score_cap", 3.09))

    parts = parts_df.copy()
    if not include_non_retrofit_eligible and "retrofit_eligible" in parts.columns:
        parts = parts[parts["retrofit_eligible"].astype(bool)].copy()

    if parts.empty:
        return pd.DataFrame(
            columns=[
                "loc_id",
                "part_id",
                "part_number",
                "part_class",
                "retrofit_aircraft_planned",
                "provisioning_weeks",
                "base_provisioning_qty",
                "infant_mortality_qty",
                "provisioning_safety_stock",
                "gross_provisioning_qty",
                "current_available_qty",
                "net_provisioning_order_qty",
                "estimated_provisioning_cost_usd",
            ]
        )

    fleet = fleet_schedule_df.copy()
    fleet["week_start_date"] = pd.to_datetime(fleet["week_start_date"])
    loc_retrofit = (
        fleet.groupby("loc_id", as_index=False)
        .agg(
            retrofit_aircraft_planned=("retrofit_aircraft_count", "sum"),
            active_weeks=("week_start_date", "nunique"),
        )
    )

    locs = locations_df[["loc_id", "loc_name", "loc_type", "region"]].drop_duplicates(subset=["loc_id"])
    grid = locs.merge(loc_retrofit, on="loc_id", how="left")
    grid["retrofit_aircraft_planned"] = grid["retrofit_aircraft_planned"].fillna(0.0)
    grid["active_weeks"] = grid["active_weeks"].fillna(1.0).clip(lower=1.0)

    # Cross join location retrofit demand with eligible cabin parts
    grid["_key"] = 1
    parts["_key"] = 1
    df = grid.merge(parts, on="_key", how="inner").drop(columns=["_key"])

    # Weekly retrofit exposure per location scaled to provisioning window
    weekly_retro_ac = df["retrofit_aircraft_planned"] / df["active_weeks"]
    window_retro_ac = weekly_retro_ac * prov_weeks

    lead_weeks = (df["vendor_lead_days"].astype(float) / 7.0).clip(lower=0.25)
    effective_weeks = prov_weeks + lead_weeks

    # Base provisioning demand from spare_per_aircraft & retrofit exposure
    spare_rate = df["spare_per_aircraft"].astype(float).clip(lower=0.0)
    base_prov = window_retro_ac * spare_rate * (effective_weeks / max(1.0, prov_weeks))
    infant_mort_qty = base_prov * float(max(0.0, infant_mortality_factor))

    # Service-level z-score by part class
    csl_series = df["part_class"].map(class_csl_map).fillna(default_csl).astype(float).clip(0.50, 0.999)
    z_scores = np.minimum(norm.ppf(csl_series), z_cap)

    # Poisson-style variability proxy scaled by lead time
    demand_std_proxy = np.sqrt(np.maximum(base_prov * 0.25, 0.1) * lead_weeks)
    prov_ss = z_scores * demand_std_proxy

    gross_qty = np.ceil(base_prov + infant_mort_qty + prov_ss).astype(int)
    gross_qty = np.maximum(gross_qty, 0)

    df["provisioning_weeks"] = round(prov_weeks, 2)
    df["base_provisioning_qty"] = np.ceil(base_prov).astype(int)
    df["infant_mortality_qty"] = np.ceil(infant_mort_qty).astype(int)
    df["provisioning_safety_stock"] = np.ceil(prov_ss).astype(int)
    df["gross_provisioning_qty"] = gross_qty

    if stock_snapshot_df is not None and not stock_snapshot_df.empty:
        snap = stock_snapshot_df.copy()
        snap["snapshot_date"] = pd.to_datetime(snap["snapshot_date"])
        latest_dt = snap["snapshot_date"].max()
        latest_snap = snap[snap["snapshot_date"] == latest_dt].copy()
        latest_snap["available_stock"] = (
            latest_snap["on_hand_svc"] + latest_snap["in_transit_po"] - latest_snap["reserved_maint"]
        ).clip(lower=0)
        avail_map = (
            latest_snap.groupby(["loc_id", "part_id"], as_index=False)["available_stock"]
            .sum()
        )
        df = df.merge(avail_map, on=["loc_id", "part_id"], how="left")
        df["current_available_qty"] = df["available_stock"].fillna(0).astype(int)
        df = df.drop(columns=["available_stock"])
    else:
        df["current_available_qty"] = 0

    df["net_provisioning_order_qty"] = (df["gross_provisioning_qty"] - df["current_available_qty"]).clip(lower=0).astype(int)
    df["estimated_provisioning_cost_usd"] = (
        df["net_provisioning_order_qty"] * df["unit_cost_usd"].astype(float)
    ).round(2)

    out_cols = [
        "loc_id",
        "loc_type",
        "part_id",
        "part_number",
        "description",
        "cabin_zone",
        "part_class",
        "criticality_tier",
        "retrofit_aircraft_planned",
        "provisioning_weeks",
        "base_provisioning_qty",
        "infant_mortality_qty",
        "provisioning_safety_stock",
        "gross_provisioning_qty",
        "current_available_qty",
        "net_provisioning_order_qty",
        "unit_cost_usd",
        "estimated_provisioning_cost_usd",
    ]
    return df[out_cols].sort_values(
        ["estimated_provisioning_cost_usd", "net_provisioning_order_qty"],
        ascending=[False, False],
    ).reset_index(drop=True)