"""Inventory optimization, EOQ, safety stock, ROP, MOC, and cycle-count reconciliation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm


def compute_inventory_controls(
    parts_df: pd.DataFrame,
    locations_df: pd.DataFrame,
    stock_snapshot_df: pd.DataFrame,
    forecasts_df: pd.DataFrame,
    orders_df: pd.DataFrame | None = None,
    planning_cfg: dict[str, Any] | None = None,
    inventory_cfg: dict[str, Any] | None = None,
    forecast_col: str = "ml_fcst",
) -> pd.DataFrame:
    """Calculate EOQ, safety stock, ROP, MOC, surplus/buyback flags, and reconciliation metrics.

    Uses `demand_forecasts_13w.parquet` (`ml_fcst` by default, with fallback to
    `ensemble_fcst`) to derive expected weekly demand and Average Monthly Usage (AMU),
    then joins the latest `stock_snapshot` and optional empirical lead-time slippage from
    `purchase_and_repair_orders`.
    """
    planning_cfg = planning_cfg or {}
    inventory_cfg = inventory_cfg or {}

    eoq_cfg = inventory_cfg.get("eoq_policy", {})
    ss_cfg = inventory_cfg.get("safety_stock_and_rop", {})
    cov_cfg = inventory_cfg.get("coverage_and_surplus", {})
    rec_cfg = inventory_cfg.get("reconciliation", {})
    svc_cfg = planning_cfg.get("service_targets", {})

    order_cost = float(eoq_cfg.get("default_order_cost_usd", 120.0))
    holding_rate = float(eoq_cfg.get("annual_holding_cost_rate", 0.24))
    min_order_qty = int(eoq_cfg.get("min_order_qty", 1))
    round_eoq = bool(eoq_cfg.get("round_to_integer", True))

    z_cap = float(ss_cfg.get("z_score_cap", 3.09))
    min_ss = int(ss_cfg.get("min_safety_stock_units", 1))

    days_per_month = float(cov_cfg.get("months_of_coverage_days", 30.4375))
    high_moc_thresh = float(cov_cfg.get("high_moc_threshold_months", 9.0))
    slow_max_amu = float(cov_cfg.get("slow_moving_max_amu", 1.5))
    surplus_min_val = float(cov_cfg.get("surplus_min_value_usd", 500.0))
    buyback_moc_thresh = float(cov_cfg.get("buyback_eligible_moc_months", 12.0))
    buyback_rate = float(cov_cfg.get("buyback_recovery_rate", 0.55))

    acc_var_pct = float(rec_cfg.get("acceptable_variance_pct", 0.02))
    acc_abs_units = float(rec_cfg.get("acceptable_abs_variance_units", 1))
    crit_disc_val = float(rec_cfg.get("critical_discrepancy_value_usd", 1000.0))

    default_csl = float(svc_cfg.get("default_cycle_service_level", 0.95))
    class_csl_map = svc_cfg.get("part_class_service_level", {})

    # 1. Latest stock snapshot per (loc_id, part_id)
    snap = stock_snapshot_df.copy()
    snap["snapshot_date"] = pd.to_datetime(snap["snapshot_date"])
    latest_dt = snap["snapshot_date"].max()
    latest_snap = snap[snap["snapshot_date"] == latest_dt].copy()

    # 2. Aggregate 13-week forecasts into weekly rate, std, and AMU
    fcst = forecasts_df.copy()
    chosen_col = forecast_col if forecast_col in fcst.columns else "ensemble_fcst"
    fcst_agg = (
        fcst.groupby(["part_id", "loc_id"], as_index=False)
        .agg(
            fcst_13w_qty=(chosen_col, "sum"),
            fcst_weekly_mean=(chosen_col, "mean"),
            fcst_weekly_std=(chosen_col, "std"),
            amu_est=("avg_monthly_usage_est", "mean")
            if "avg_monthly_usage_est" in fcst.columns
            else (chosen_col, lambda s: float(s.mean()) * (days_per_month / 7.0)),
        )
    )
    fcst_agg["fcst_weekly_std"] = fcst_agg["fcst_weekly_std"].fillna(0.0)

    # 3. Optional empirical lead-time slippage in days from closed orders
    slip_map: dict[tuple[str, str], float] = {}
    if orders_df is not None and not orders_df.empty:
        ord_work = orders_df.copy()
        closed = ord_work[ord_work["status"] == "closed"].copy()
        if not closed.empty:
            promised = pd.to_datetime(closed["promised_date"])
            actual = pd.to_datetime(closed["actual_receipt_date"])
            closed["slip_days"] = (actual - promised).dt.days.clip(lower=0.0)
            slip_grp = closed.groupby(["part_id", "loc_id"], as_index=False)["slip_days"].std().fillna(0.0)
            slip_map = {
                (str(r["part_id"]), str(r["loc_id"])): float(r["slip_days"])
                for _, r in slip_grp.iterrows()
            }

    # 4. Merge master tables, snapshot, and forecasts
    parts_cols = [
        "part_id",
        "part_number",
        "description",
        "cabin_zone",
        "part_class",
        "criticality_tier",
        "unit_cost_usd",
        "repair_cost_usd",
        "vendor_lead_days",
        "repair_tat_days",
    ]
    df = (
        latest_snap.merge(parts_df[parts_cols].drop_duplicates("part_id"), on="part_id", how="left")
        .merge(
            locations_df[["loc_id", "loc_type", "region", "service_tier"]].drop_duplicates("loc_id"),
            on="loc_id",
            how="left",
        )
        .merge(fcst_agg, on=["part_id", "loc_id"], how="left")
    )

    df["fcst_13w_qty"] = df["fcst_13w_qty"].fillna(0.0)
    df["fcst_weekly_mean"] = df["fcst_weekly_mean"].fillna(0.0)
    df["fcst_weekly_std"] = df["fcst_weekly_std"].fillna(0.0)
    df["amu_est"] = df["amu_est"].fillna(df["fcst_weekly_mean"] * (days_per_month / 7.0))

    # Lead time in days & weeks (incorporating observed slip std as lead-time std proxy)
    nominal_lt_days = np.where(
        df["part_class"] == "rotable",
        np.maximum(df["repair_tat_days"].astype(float), 1.0),
        np.maximum(df["vendor_lead_days"].astype(float), 1.0),
    )
    lt_std_days = np.array(
        [slip_map.get((str(r["part_id"]), str(r["loc_id"])), 2.5) for _, r in df.iterrows()],
        dtype=float,
    )
    lt_weeks = nominal_lt_days / 7.0
    lt_std_weeks = lt_std_days / 7.0

    # Service-level z-score
    csl = df["part_class"].map(class_csl_map).fillna(default_csl).astype(float).clip(0.50, 0.999)
    z_score = np.minimum(norm.ppf(csl), z_cap)

    # Safety stock & Reorder Point (ROP)
    d_bar = df["fcst_weekly_mean"].to_numpy(dtype=float)
    sigma_d = df["fcst_weekly_std"].to_numpy(dtype=float)
    ss_raw = z_score * np.sqrt(np.maximum(lt_weeks * (sigma_d**2) + (d_bar**2) * (lt_std_weeks**2), 0.0))
    safety_stock = np.maximum(np.ceil(ss_raw).astype(int), min_ss)
    rop = np.ceil(d_bar * lt_weeks + safety_stock).astype(int)

    # EOQ
    annual_demand = np.maximum(df["amu_est"].to_numpy(dtype=float) * 12.0, 0.0)
    unit_cost = np.maximum(df["unit_cost_usd"].to_numpy(dtype=float), 0.01)
    holding_cost_unit_yr = np.maximum(unit_cost * holding_rate, 0.01)
    eoq_raw = np.sqrt((2.0 * annual_demand * order_cost) / holding_cost_unit_yr)
    eoq = np.maximum(np.ceil(eoq_raw).astype(int) if round_eoq else eoq_raw, min_order_qty)

    # Inventory position, net available & Months of Coverage (MOC)
    total_stock = (df["on_hand_svc"] + df["on_hand_unsvc"] + df["in_repair"] + df["in_transit_po"]).astype(float)
    net_available = np.maximum(df["on_hand_svc"] + df["in_transit_po"] - df["reserved_maint"], 0).astype(float)
    inventory_position = (df["on_hand_svc"] + df["in_transit_po"] + df["in_repair"]).astype(float)

    amu_safe = np.maximum(df["amu_est"].to_numpy(dtype=float), 0.05)
    moc_total = total_stock / amu_safe
    moc_net = net_available / amu_safe

    # Suggested replenishment order qty
    rop_gap = np.maximum(rop - inventory_position, 0.0)
    suggested_order_qty = np.where(rop_gap > 0, np.maximum(np.ceil(rop_gap).astype(int), eoq), 0)

    # Surplus & contractual buyback flags
    stock_value_usd = total_stock * unit_cost
    is_slow_moving = df["amu_est"] <= slow_max_amu
    surplus_flag = (moc_total >= high_moc_thresh) & (stock_value_usd >= surplus_min_val)
    buyback_eligible_flag = surplus_flag & (moc_total >= buyback_moc_thresh)
    estimated_buyback_recovery_usd = np.where(
        buyback_eligible_flag,
        total_stock * unit_cost * buyback_rate,
        0.0,
    )

    # Cycle-count reconciliation checks
    var_qty = (
        df["count_variance_qty"]
        if "count_variance_qty" in df.columns
        else (df["counted_qty"] - df["book_qty"])
    )
    abs_var_qty = var_qty.abs()
    book_safe = np.maximum(df["book_qty"].astype(float), 1.0)
    var_pct = abs_var_qty / book_safe
    var_value_usd = abs_var_qty * unit_cost

    reconciliation_exception_flag = (abs_var_qty > acc_abs_units) & (var_pct > acc_var_pct)
    critical_discrepancy_flag = reconciliation_exception_flag & (var_value_usd >= crit_disc_val)

    df["forecast_model_used"] = chosen_col
    df["effective_lead_days"] = np.round(nominal_lt_days, 1)
    df["target_csl"] = np.round(csl, 3)
    df["safety_stock_units"] = safety_stock
    df["reorder_point_units"] = rop
    df["eoq_units"] = eoq
    df["net_available_qty"] = net_available.astype(int)
    df["inventory_position_qty"] = inventory_position.astype(int)
    df["total_stock_qty"] = total_stock.astype(int)
    df["moc_net_months"] = np.round(moc_net, 2)
    df["moc_total_months"] = np.round(moc_total, 2)
    df["suggested_order_qty"] = suggested_order_qty.astype(int)
    df["stock_value_usd"] = np.round(stock_value_usd, 2)
    df["is_slow_moving"] = is_slow_moving
    df["surplus_flag"] = surplus_flag
    df["buyback_eligible_flag"] = buyback_eligible_flag
    df["estimated_buyback_recovery_usd"] = np.round(estimated_buyback_recovery_usd, 2)
    df["count_variance_qty"] = var_qty.astype(int)
    df["abs_count_variance_qty"] = abs_var_qty.astype(int)
    df["variance_value_usd"] = np.round(var_value_usd, 2)
    df["reconciliation_exception_flag"] = reconciliation_exception_flag
    df["critical_discrepancy_flag"] = critical_discrepancy_flag

    return df.sort_values(["critical_discrepancy_flag", "suggested_order_qty", "stock_value_usd"], ascending=[False, False, False]).reset_index(drop=True)
