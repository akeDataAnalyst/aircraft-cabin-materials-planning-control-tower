"""Unified planner action queue ranking replenishment, transfers, repairs, audits, and buybacks."""

from __future__ import annotations

import pandas as pd


def build_ranked_action_queue(
    inventory_controls_df: pd.DataFrame | None = None,
    rotable_float_df: pd.DataFrame | None = None,
    transfers_df: pd.DataFrame | None = None,
    provisioning_df: pd.DataFrame | None = None,
    supplier_scorecard_df: pd.DataFrame | None = None,
    top_n: int = 50,
) -> pd.DataFrame:
    """Combine and score actionable MRO planning tasks into a single prioritized queue."""
    actions: list[dict[str, object]] = []

    # 1. Critical cycle-count audits
    if inventory_controls_df is not None and not inventory_controls_df.empty:
        audits = inventory_controls_df[inventory_controls_df["critical_discrepancy_flag"].astype(bool)]
        for _, r in audits.iterrows():
            val = float(r.get("variance_value_usd", 0.0))
            actions.append(
                {
                    "action_type": "CYCLE_COUNT_AUDIT",
                    "priority_rank": 1,
                    "loc_id": r["loc_id"],
                    "part_id": r["part_id"],
                    "part_number": r.get("part_number", ""),
                    "vendor_id": "",
                    "qty": int(r.get("abs_count_variance_qty", 0)),
                    "financial_impact_usd": round(val, 2),
                    "urgency_score": round(90.0 + min(val / 1000.0, 10.0), 2),
                    "rationale": f"Book vs count variance {int(r.get('count_variance_qty', 0))} (${val:,.0f})",
                }
            )

        # 2. Replenishment POs
        reorders = inventory_controls_df[inventory_controls_df["suggested_order_qty"] > 0]
        for _, r in reorders.iterrows():
            qty = int(r["suggested_order_qty"])
            val = qty * float(r.get("unit_cost_usd", 0.0))
            actions.append(
                {
                    "action_type": "REPLENISH_PO",
                    "priority_rank": 2,
                    "loc_id": r["loc_id"],
                    "part_id": r["part_id"],
                    "part_number": r.get("part_number", ""),
                    "vendor_id": "",
                    "qty": qty,
                    "financial_impact_usd": round(val, 2),
                    "urgency_score": round(75.0 + min(val / 5000.0, 15.0), 2),
                    "rationale": f"Below ROP ({int(r['inventory_position_qty'])} < {int(r['reorder_point_units'])}); EOQ/order {qty}",
                }
            )

        # 3. Buyback / surplus disposition
        buybacks = inventory_controls_df[inventory_controls_df["buyback_eligible_flag"].astype(bool)]
        for _, r in buybacks.iterrows():
            rec = float(r.get("estimated_buyback_recovery_usd", 0.0))
            actions.append(
                {
                    "action_type": "SURPLUS_BUYBACK",
                    "priority_rank": 5,
                    "loc_id": r["loc_id"],
                    "part_id": r["part_id"],
                    "part_number": r.get("part_number", ""),
                    "vendor_id": "",
                    "qty": int(r.get("total_stock_qty", 0)),
                    "financial_impact_usd": round(rec, 2),
                    "urgency_score": round(40.0 + min(rec / 25000.0, 20.0), 2),
                    "rationale": f"MOC {float(r['moc_total_months']):.1f}m; est. recovery ${rec:,.0f}",
                }
            )

    # 4. Overdue rotable repair expediting
    if rotable_float_df is not None and not rotable_float_df.empty:
        overdue = rotable_float_df[rotable_float_df["overdue_repair_orders"] > 0]
        for _, r in overdue.iterrows():
            wip = float(r.get("repair_wip_value_usd", 0.0))
            days_late = int(r.get("max_days_overdue", 0))
            actions.append(
                {
                    "action_type": "EXPEDITE_REPAIR",
                    "priority_rank": 2,
                    "loc_id": r["loc_id"],
                    "part_id": r["part_id"],
                    "part_number": r.get("part_number", ""),
                    "vendor_id": "VND-MRO-REP",
                    "qty": int(r["overdue_repair_orders"]),
                    "financial_impact_usd": round(wip, 2),
                    "urgency_score": round(80.0 + min(days_late * 1.5, 18.0), 2),
                    "rationale": f"{int(r['overdue_repair_orders'])} overdue repair(s), max +{days_late}d past grace",
                }
            )

    # 5. Hub-to-outstation transfers
    if transfers_df is not None and not transfers_df.empty:
        for _, r in transfers_df.iterrows():
            prot = float(r.get("protected_stock_value_usd", 0.0))
            hold_note = " [AUDIT HOLD]" if bool(r.get("audit_hold_flag", False)) else ""
            actions.append(
                {
                    "action_type": "HUB_TRANSFER",
                    "priority_rank": 3,
                    "loc_id": r["target_loc_id"],
                    "part_id": r["part_id"],
                    "part_number": r.get("part_number", ""),
                    "vendor_id": "",
                    "qty": int(r["transfer_qty"]),
                    "financial_impact_usd": round(prot, 2),
                    "urgency_score": round(68.0 + (12.0 if r.get("priority") == "P1-AOG/Overdue" else 0.0), 2),
                    "rationale": f"Transfer {int(r['transfer_qty'])} from {r['source_loc_id']} ({r['priority']}){hold_note}",
                }
            )

    # 6. Retrofit initial provisioning POs
    if provisioning_df is not None and not provisioning_df.empty:
        prov_orders = provisioning_df[provisioning_df["net_provisioning_order_qty"] > 0]
        for _, r in prov_orders.iterrows():
            cost = float(r.get("estimated_provisioning_cost_usd", 0.0))
            actions.append(
                {
                    "action_type": "RETROFIT_PROVISION_PO",
                    "priority_rank": 4,
                    "loc_id": r["loc_id"],
                    "part_id": r["part_id"],
                    "part_number": r.get("part_number", ""),
                    "vendor_id": "",
                    "qty": int(r["net_provisioning_order_qty"]),
                    "financial_impact_usd": round(cost, 2),
                    "urgency_score": round(55.0 + min(cost / 10000.0, 15.0), 2),
                    "rationale": f"Retrofit net order {int(r['net_provisioning_order_qty'])} for {int(r['retrofit_aircraft_planned'])} AC",
                }
            )

    # 7. Vendor SLA escalations
    if supplier_scorecard_df is not None and not supplier_scorecard_df.empty:
        esc = supplier_scorecard_df[supplier_scorecard_df["sla_tier"] != "Tier-1 Strategic"]
        for _, r in esc.iterrows():
            val = float(r.get("total_order_value_usd", 0.0))
            actions.append(
                {
                    "action_type": "VENDOR_SLA_REVIEW",
                    "priority_rank": 4,
                    "loc_id": "NETWORK",
                    "part_id": "",
                    "part_number": "",
                    "vendor_id": r["vendor_id"],
                    "qty": int(r.get("overdue_orders", 0)),
                    "financial_impact_usd": round(val, 2),
                    "urgency_score": round(100.0 - float(r.get("sla_score", 70.0)), 2),
                    "rationale": f"{r['sla_tier']} (SLA {float(r['sla_score']):.1f}, OTD {float(r['otd_grace_rate']):.1%})",
                }
            )

    cols = [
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
    if not actions:
        return pd.DataFrame(columns=cols)

    queue = pd.DataFrame(actions)[cols].sort_values(
        ["priority_rank", "urgency_score", "financial_impact_usd"],
        ascending=[True, False, False],
    )
    return queue.head(int(top_n)).reset_index(drop=True)
