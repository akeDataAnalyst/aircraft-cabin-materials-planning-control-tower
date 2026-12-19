"""Vendor & MRO repair-station SLA scorecards, TAT variance, and risk tiers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_supplier_scorecard(
    orders_df: pd.DataFrame,
    parts_df: pd.DataFrame | None = None,
    planning_cfg: dict[str, Any] | None = None,
    as_of_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Compute OTD, average lead-time/TAT slippage, overdue rate, and composite SLA score."""
    planning_cfg = planning_cfg or {}
    sla_cfg = planning_cfg.get("vendor_sla", {})

    grace_days = float(sla_cfg.get("grace_days", 3.0))
    otd_target = float(sla_cfg.get("otd_target", 0.90))
    w_otd = float(sla_cfg.get("weight_otd", 0.45))
    w_slip = float(sla_cfg.get("weight_slip", 0.30))
    w_overdue = float(sla_cfg.get("weight_overdue", 0.25))

    if orders_df is None or orders_df.empty:
        return pd.DataFrame()

    df = orders_df.copy()
    df["order_dt"] = pd.to_datetime(df["order_date"])
    df["promised_dt"] = pd.to_datetime(df["promised_date"])
    df["actual_dt"] = pd.to_datetime(df["actual_receipt_date"])

    ref_dt = (
        pd.to_datetime(as_of_date)
        if as_of_date is not None
        else df["actual_dt"].max()
    )
    if pd.isna(ref_dt):
        ref_dt = df["promised_dt"].max()

    df["promised_lead_days"] = (df["promised_dt"] - df["order_dt"]).dt.days.astype(float)
    is_closed = df["status"] == "closed"
    is_open_like = df["status"].isin(["open", "overdue", "partial"])

    df["actual_slip_days"] = np.where(
        is_closed & df["actual_dt"].notna(),
        (df["actual_dt"] - df["promised_dt"]).dt.days.astype(float),
        np.nan,
    )
    df["on_time_grace_flag"] = np.where(
        is_closed & df["actual_slip_days"].notna(),
        df["actual_slip_days"] <= grace_days,
        np.nan,
    )
    df["open_days_past_due"] = np.where(
        is_open_like,
        np.maximum((ref_dt - df["promised_dt"]).dt.days.astype(float), 0.0),
        0.0,
    )
    df["is_overdue_flag"] = (df["status"] == "overdue") | (
        is_open_like & (df["open_days_past_due"] > grace_days)
    )

    if parts_df is not None and not parts_df.empty:
        part_cols = [
            c for c in ["part_id", "part_class", "unit_cost_usd"] if c in parts_df.columns
        ]
        df = df.merge(
            parts_df[part_cols].drop_duplicates("part_id"),
            on="part_id",
            how="left",
            suffixes=("", "_part"),
        )
        if "part_class_part" in df.columns:
            df["part_class"] = (
                df["part_class"].fillna(df["part_class_part"])
                if "part_class" in df.columns
                else df["part_class_part"]
            )
        elif "part_class" not in df.columns:
            df["part_class"] = "unknown"

        if "unit_cost_usd_part" in df.columns:
            df["unit_cost_usd"] = (
                df["unit_cost_usd"].fillna(df["unit_cost_usd_part"])
                if "unit_cost_usd" in df.columns
                else df["unit_cost_usd_part"]
            )
        elif "unit_cost_usd" not in df.columns:
            df["unit_cost_usd"] = 0.0
    else:
        if "part_class" not in df.columns:
            df["part_class"] = "unknown"
        if "unit_cost_usd" not in df.columns:
            df["unit_cost_usd"] = 0.0

    qty_col = next(
        (c for c in ["order_qty", "qty", "ordered_qty"] if c in df.columns),
        None,
    )
    qty_vals = df[qty_col].fillna(0.0).astype(float) if qty_col else 1.0
    df["order_value_usd"] = qty_vals * df["unit_cost_usd"].fillna(0.0).astype(float)

    rows: list[dict[str, Any]] = []
    for (vendor_id, order_type), grp in df.groupby(["vendor_id", "order_type"], as_index=False):
        total_orders = int(len(grp))
        closed_grp = grp[grp["status"] == "closed"]
        closed_cnt = int(len(closed_grp))
        open_cnt = int(grp["status"].isin(["open", "partial"]).sum())
        overdue_cnt = int(grp["is_overdue_flag"].sum())

        otd_rate = (
            float(closed_grp["on_time_grace_flag"].mean())
            if closed_cnt > 0 and closed_grp["on_time_grace_flag"].notna().any()
            else 0.0
        )
        avg_slip = (
            float(closed_grp["actual_slip_days"].mean())
            if closed_cnt > 0 and closed_grp["actual_slip_days"].notna().any()
            else 0.0
        )
        std_slip = (
            float(closed_grp["actual_slip_days"].std(ddof=0))
            if closed_cnt > 1 and closed_grp["actual_slip_days"].notna().any()
            else 0.0
        )
        avg_lead = float(grp["promised_lead_days"].mean())
        overdue_rate = overdue_cnt / max(total_orders, 1)

        otd_score = float(np.clip((otd_rate / max(otd_target, 0.01)) * 100.0, 0.0, 100.0))
        slip_score = float(np.clip(100.0 - max(avg_slip - grace_days, 0.0) * 12.0, 0.0, 100.0))
        overdue_score = float(np.clip(100.0 - overdue_rate * 250.0, 0.0, 100.0))

        w_sum = max(w_otd + w_slip + w_overdue, 1e-6)
        sla_score = (w_otd * otd_score + w_slip * slip_score + w_overdue * overdue_score) / w_sum

        if sla_score >= 85.0 and overdue_rate <= 0.05:
            tier = "Tier-1 Strategic"
        elif sla_score >= 70.0:
            tier = "Tier-2 Watchlist"
        else:
            tier = "Tier-3 Escalate"

        rows.append(
            {
                "vendor_id": vendor_id,
                "order_type": order_type,
                "total_orders": total_orders,
                "closed_orders": closed_cnt,
                "open_orders": open_cnt,
                "overdue_orders": overdue_cnt,
                "overdue_rate": round(overdue_rate, 4),
                "otd_grace_rate": round(otd_rate, 4),
                "avg_promised_lead_days": round(avg_lead, 2),
                "avg_slip_days": round(avg_slip, 2),
                "std_slip_days": round(std_slip, 2),
                "total_order_value_usd": round(float(grp["order_value_usd"].sum()), 2),
                "sla_score": round(sla_score, 2),
                "sla_tier": tier,
            }
        )

    out = pd.DataFrame(rows)
    return out.sort_values(["sla_score", "total_order_value_usd"], ascending=[True, False]).reset_index(drop=True)
