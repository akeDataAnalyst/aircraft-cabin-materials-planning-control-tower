"""Synthetic data generator for Aircraft Cabin Materials Planning & Inventory Control Tower."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


CABIN_PART_CATALOG: list[tuple[str, str, str, str, str, float, float, int, int, int | None, bool, float]] = [
    ("PRT-001", "PN-IFE-4001", "17-inch OLED Seatback Display", "ife", "rotable", "A", 4800.0, 950.0, 35, 21, None, True, 0.04),
    ("PRT-002", "PN-IFE-4002", "Seat Power Supply Unit (PSU)", "ife", "rotable", "A", 2150.0, 420.0, 28, 18, None, True, 0.06),
    ("PRT-003", "PN-SEA-1101", "Business Suite Recliner Actuator", "seating", "rotable", "A", 3600.0, 740.0, 40, 24, None, True, 0.05),
    ("PRT-004", "PN-GAL-2101", "Galley Chiller Compressor Unit", "galley", "rotable", "A", 5400.0, 1100.0, 45, 25, None, False, 0.03),
    ("PRT-005", "PN-LAV-3101", "Vacuum Lavatory Flush Valve", "lavatory", "rotable", "B", 1450.0, 310.0, 25, 16, None, False, 0.04),
    ("PRT-006", "PN-LIT-5101", "Mood Lighting LED Driver Module", "lighting", "bfe_ife", "B", 890.0, 210.0, 21, 14, None, True, 0.05),
    ("PRT-007", "PN-IFE-4009", "USB-C Fast Charge Bezel Assembly", "ife", "bfe_ife", "B", 340.0, 95.0, 18, 12, None, True, 0.08),
    ("PRT-008", "PN-SEA-1108", "Tray Table Latch & Hinge Kit", "seating", "expendable", "B", 115.0, 0.0, 14, 0, None, True, 0.12),
    ("PRT-009", "PN-SEA-1114", "Seat Cover Dress Kit (Economy)", "seating", "expendable", "B", 260.0, 0.0, 21, 0, None, True, 0.10),
    ("PRT-010", "PN-GAL-2109", "Galley Cart Retention Latch", "galley", "expendable", "B", 95.0, 0.0, 14, 0, None, False, 0.09),
    ("PRT-011", "PN-LAV-3106", "Lavatory Faucet Aerator Assembly", "lavatory", "expendable", "C", 68.0, 0.0, 12, 0, None, False, 0.07),
    ("PRT-012", "PN-LIT-5112", "Reading Light Lens & Switch", "lighting", "expendable", "C", 54.0, 0.0, 10, 0, None, True, 0.10),
    ("PRT-013", "PN-CON-6101", "Cabin Disinfectant & Sealant Kit", "galley", "consumable", "C", 42.0, 0.0, 7, 0, 365, False, 0.15),
    ("PRT-014", "PN-CON-6102", "Acoustic Trim Tape Roll", "seating", "consumable", "C", 28.0, 0.0, 7, 0, 540, True, 0.18),
    ("PRT-015", "PN-CON-6103", "Lavatory Odor Neutralizer Cartridge", "lavatory", "consumable", "C", 19.0, 0.0, 10, 0, 270, False, 0.22),
    ("PRT-016", "PN-IFE-4015", "Cabin Wi-Fi WAP Transceiver", "ife", "rotable", "A", 4100.0, 820.0, 32, 20, None, True, 0.03),
]


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_parts_master() -> pd.DataFrame:
    columns = [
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
        "shelf_life_days",
        "retrofit_eligible",
        "spare_per_aircraft",
    ]
    return pd.DataFrame(CABIN_PART_CATALOG, columns=columns)


def build_locations(locations_cfg: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for item in locations_cfg["locations"]:
        rows.append(
            {
                "loc_id": item["loc_id"],
                "loc_name": item["loc_name"],
                "loc_type": item["loc_type"],
                "region": item["region"],
                "service_tier": item["service_tier"],
                "expedite_multiplier": float(item["expedite_multiplier"]),
                "transfer_lead_days": int(item["transfer_lead_days"]),
                "capacity_units": int(item["capacity_units"]),
            }
        )
    return pd.DataFrame(rows)


def generate_all_tables(
    planning_cfg: dict[str, Any],
    inventory_cfg: dict[str, Any],
    locations_cfg: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    sim_cfg = planning_cfg["simulation"]
    seed = int(sim_cfg.get("seed", 42))
    rng = np.random.default_rng(seed)

    start_date = date.fromisoformat(str(sim_cfg["start_date"]))
    num_weeks = int(sim_cfg["num_weeks"])
    lag_min, lag_max = [int(x) for x in sim_cfg["reporting_lag_days_range"]]
    anomaly_rates = sim_cfg["anomaly_rates"]

    parts_df = build_parts_master()
    locs_df = build_locations(locations_cfg)

    week_dates = [start_date + timedelta(weeks=w) for w in range(num_weeks)]

    # 1. Fleet maintenance schedule per week and location
    fleet_rows: list[dict[str, Any]] = []
    for w_idx, wk in enumerate(week_dates):
        for _, loc in locs_df.iterrows():
            is_hub = loc["loc_type"] == "main_hub"
            base_ac = int(rng.integers(28, 38)) if is_hub else int(rng.integers(6, 13))
            heavy_checks = int(rng.binomial(2 if is_hub else 1, 0.35))
            # Planned cabin retrofit wave between week 35 and week 95
            in_retrofit_wave = 35 <= w_idx <= 95
            retrofit_ac = int(rng.binomial(3 if is_hub else 1, 0.45)) if in_retrofit_wave else 0
            fleet_rows.append(
                {
                    "week_start_date": wk,
                    "loc_id": loc["loc_id"],
                    "active_cabin_aircraft": base_ac,
                    "heavy_checks_scheduled": heavy_checks,
                    "retrofit_aircraft_count": retrofit_ac,
                }
            )
    fleet_df = pd.DataFrame(fleet_rows)

    # 2. Weekly usage & operational events
    usage_rows: list[dict[str, Any]] = []
    event_counter = 1
    event_types = ["routine_line", "heavy_check", "retrofit_mod", "aog_event", "cabin_damage"]

    fleet_lookup = {
        (row["week_start_date"], row["loc_id"]): row
        for _, row in fleet_df.iterrows()
    }

    for w_idx, wk in enumerate(week_dates):
        for _, loc in locs_df.iterrows():
            f_row = fleet_lookup[(wk, loc["loc_id"])]
            ac_count = f_row["active_cabin_aircraft"]
            heavy_cnt = f_row["heavy_checks_scheduled"]
            retro_cnt = f_row["retrofit_aircraft_count"]

            for _, part in parts_df.iterrows():
                part_class = part["part_class"]
                base_rate = ac_count * float(part["spare_per_aircraft"]) * 0.25
                if part_class in ("expendable", "consumable"):
                    base_rate *= 2.2
                elif part_class == "bfe_ife":
                    base_rate *= 1.3

                # Maintenance & retrofit uplift
                maint_boost = heavy_cnt * 0.45 + retro_cnt * (1.8 if part["retrofit_eligible"] else 0.15)
                expected_demand = max(0.05, base_rate + maint_boost)

                anomaly_flag = None
                stockout_flag = False

                if rng.random() < float(anomaly_rates.get("outage_streak", 0.05)) and part_class != "consumable":
                    demand_qty = 0
                    stockout_flag = True
                    anomaly_flag = "outage_streak"
                else:
                    demand_qty = int(rng.poisson(expected_demand))
                    if rng.random() < float(anomaly_rates.get("usage_spike_retrofit", 0.08)) and part["retrofit_eligible"]:
                        demand_qty += int(rng.integers(3, 9))
                        anomaly_flag = "usage_spike_retrofit"

                ev_type = str(rng.choice(event_types, p=[0.52, 0.14, 0.12, 0.07, 0.15]))
                if retro_cnt > 0 and part["retrofit_eligible"] and rng.random() < 0.45:
                    ev_type = "retrofit_mod"
                elif heavy_cnt > 0 and rng.random() < 0.35:
                    ev_type = "heavy_check"

                unit_price_obs = float(part["unit_cost_usd"])
                if rng.random() < float(anomaly_rates.get("price_glitch", 0.015)):
                    unit_price_obs = round(unit_price_obs * float(rng.choice([0.1, 4.5])), 2)
                    anomaly_flag = "price_glitch" if anomaly_flag is None else f"{anomaly_flag}|price_glitch"

                lag_days = int(rng.integers(lag_min, lag_max + 1))
                usage_rows.append(
                    {
                        "event_id": f"EVT-{event_counter:07d}",
                        "week_start_date": wk,
                        "part_id": part["part_id"],
                        "loc_id": loc["loc_id"],
                        "event_type": ev_type,
                        "demand_qty": demand_qty,
                        "stockout_flag": stockout_flag,
                        "reporting_lag_days": lag_days,
                        "unit_price_observed_usd": unit_price_obs,
                        "data_anomaly_flag": anomaly_flag,
                    }
                )
                event_counter += 1

    usage_df = pd.DataFrame(usage_rows)

    # 3. Stock snapshot at key checkpoints (every 4 weeks + final week)
    snapshot_dates = [week_dates[i] for i in range(0, num_weeks, 4)]
    if week_dates[-1] not in snapshot_dates:
        snapshot_dates.append(week_dates[-1])

    snap_rows: list[dict[str, Any]] = []
    for snap_dt in snapshot_dates:
        for _, loc in locs_df.iterrows():
            is_hub = loc["loc_type"] == "main_hub"
            for _, part in parts_df.iterrows():
                is_rotable = part["part_class"] == "rotable"
                svc_base = int(rng.integers(12, 35) if is_hub else rng.integers(2, 10))
                if not is_rotable:
                    svc_base *= 2

                unsvc_qty = int(rng.integers(0, 6)) if is_rotable else int(rng.integers(0, 2))
                in_repair_qty = int(rng.integers(1, 7)) if is_rotable else 0
                in_transit_qty = int(rng.integers(0, 8))
                reserved_qty = int(rng.integers(0, max(2, svc_base // 3)))

                book_qty = svc_base + unsvc_qty
                counted_qty = book_qty
                if rng.random() < float(anomaly_rates.get("cycle_count_variance", 0.12)):
                    delta = int(rng.choice([-4, -2, -1, 1, 2, 3]))
                    counted_qty = max(0, book_qty + delta)

                snap_rows.append(
                    {
                        "snapshot_date": snap_dt,
                        "part_id": part["part_id"],
                        "loc_id": loc["loc_id"],
                        "on_hand_svc": svc_base,
                        "on_hand_unsvc": unsvc_qty,
                        "in_transit_po": in_transit_qty,
                        "in_repair": in_repair_qty,
                        "reserved_maint": reserved_qty,
                        "book_qty": book_qty,
                        "counted_qty": counted_qty,
                    }
                )
    snap_df = pd.DataFrame(snap_rows)

    # 4. Purchase orders & repair orders
    order_rows: list[dict[str, Any]] = []
    order_counter = 1
    vendors = ["VND-SKY-IFE", "VND-AERO-SEAT", "VND-GAL-SYS", "VND-CAB-GEN", "VND-MRO-REP"]
    rotable_parts = parts_df[parts_df["part_class"] == "rotable"]

    for w_idx in range(0, num_weeks, 2):
        wk = week_dates[w_idx]
        for _, loc in locs_df.iterrows():
            # Purchase order
            p_row = parts_df.iloc[int(rng.integers(0, len(parts_df)))]
            qty = int(rng.integers(4, 25))
            lead_days = int(p_row["vendor_lead_days"])
            promised_dt = wk + timedelta(days=lead_days)

            is_late = rng.random() < float(anomaly_rates.get("late_delivery", 0.18))
            is_open = w_idx >= num_weeks - 6 and rng.random() < 0.65

            if is_open:
                actual_dt = None
                status = "overdue" if is_late else "open"
            else:
                slip_days = int(rng.integers(5, 22)) if is_late else int(rng.integers(-2, 3))
                actual_dt = promised_dt + timedelta(days=slip_days)
                status = "closed"

            order_rows.append(
                {
                    "order_id": f"ORD-{order_counter:06d}",
                    "order_type": "purchase_order",
                    "part_id": p_row["part_id"],
                    "loc_id": loc["loc_id"],
                    "vendor_id": str(rng.choice(vendors[:-1])),
                    "order_qty": qty,
                    "order_date": wk,
                    "promised_date": promised_dt,
                    "actual_receipt_date": actual_dt,
                    "status": status,
                    "unit_cost_usd": float(p_row["unit_cost_usd"]),
                }
            )
            order_counter += 1

            # Repair order for rotables
            r_row = rotable_parts.iloc[int(rng.integers(0, len(rotable_parts)))]
            r_qty = int(rng.integers(1, 5))
            tat_days = int(r_row["repair_tat_days"])
            r_promised = wk + timedelta(days=tat_days)
            is_overdue_rep = rng.random() < float(anomaly_rates.get("overdue_repair", 0.14))
            r_open = w_idx >= num_weeks - 6 and rng.random() < 0.6

            if r_open:
                r_actual = None
                r_status = "overdue" if is_overdue_rep else "open"
            else:
                r_slip = int(rng.integers(6, 25)) if is_overdue_rep else int(rng.integers(-2, 3))
                r_actual = r_promised + timedelta(days=r_slip)
                r_status = "closed"

            order_rows.append(
                {
                    "order_id": f"ORD-{order_counter:06d}",
                    "order_type": "repair_order",
                    "part_id": r_row["part_id"],
                    "loc_id": loc["loc_id"],
                    "vendor_id": "VND-MRO-REP",
                    "order_qty": r_qty,
                    "order_date": wk,
                    "promised_date": r_promised,
                    "actual_receipt_date": r_actual,
                    "status": r_status,
                    "unit_cost_usd": float(r_row["repair_cost_usd"]),
                }
            )
            order_counter += 1

    orders_df = pd.DataFrame(order_rows)

    return {
        "parts_master": parts_df,
        "locations": locs_df,
        "fleet_maintenance_schedule": fleet_df,
        "usage_and_events": usage_df,
        "stock_snapshot": snap_df,
        "purchase_and_repair_orders": orders_df,
    }


def save_tables(tables: dict[str, pd.DataFrame], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(output_dir / f"{name}.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic cabin MRO planning data.")
    parser.add_argument("--config-dir", type=Path, default=Path("config"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    planning_cfg = load_yaml(args.config_dir / "planning_parameters.yaml")
    inventory_cfg = load_yaml(args.config_dir / "inventory_policies.yaml")
    locations_cfg = load_yaml(args.config_dir / "locations.yaml")

    tables = generate_all_tables(planning_cfg, inventory_cfg, locations_cfg)
    save_tables(tables, args.output_dir)
    print(f"Generated {len(tables)} tables in {args.output_dir}")


if __name__ == "__main__":
    main()
