-- Schema for Aircraft Cabin Materials Planning & Inventory Control Tower
-- Compatible with DuckDB and standard SQL analytical engines

CREATE TABLE IF NOT EXISTS parts_master (
    part_id VARCHAR PRIMARY KEY,
    part_number VARCHAR NOT NULL,
    description VARCHAR NOT NULL,
    cabin_zone VARCHAR NOT NULL,          -- e.g., seating, galley, lavatory, ife, lighting
    part_class VARCHAR NOT NULL,         -- rotable, bfe_ife, expendable, consumable
    criticality_tier VARCHAR NOT NULL,   -- A, B, C
    unit_cost_usd DOUBLE NOT NULL,
    repair_cost_usd DOUBLE NOT NULL,
    vendor_lead_days INTEGER NOT NULL,
    repair_tat_days INTEGER NOT NULL,
    shelf_life_days INTEGER,
    retrofit_eligible BOOLEAN NOT NULL,
    spare_per_aircraft DOUBLE NOT NULL
);

CREATE TABLE IF NOT EXISTS locations (
    loc_id VARCHAR PRIMARY KEY,
    loc_name VARCHAR NOT NULL,
    loc_type VARCHAR NOT NULL,           -- main_hub, outstation
    region VARCHAR NOT NULL,
    service_tier VARCHAR NOT NULL,
    expedite_multiplier DOUBLE NOT NULL,
    transfer_lead_days INTEGER NOT NULL,
    capacity_units INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS fleet_maintenance_schedule (
    week_start_date DATE NOT NULL,
    loc_id VARCHAR NOT NULL REFERENCES locations(loc_id),
    active_cabin_aircraft INTEGER NOT NULL,
    heavy_checks_scheduled INTEGER NOT NULL,
    retrofit_aircraft_count INTEGER NOT NULL,
    PRIMARY KEY (week_start_date, loc_id)
);

CREATE TABLE IF NOT EXISTS usage_and_events (
    event_id VARCHAR PRIMARY KEY,
    week_start_date DATE NOT NULL,
    part_id VARCHAR NOT NULL REFERENCES parts_master(part_id),
    loc_id VARCHAR NOT NULL REFERENCES locations(loc_id),
    event_type VARCHAR NOT NULL,         -- routine_line, heavy_check, retrofit_mod, aog_event, cabin_damage
    demand_qty INTEGER NOT NULL,
    stockout_flag BOOLEAN NOT NULL,
    reporting_lag_days INTEGER NOT NULL,
    unit_price_observed_usd DOUBLE NOT NULL,
    data_anomaly_flag VARCHAR
);

CREATE TABLE IF NOT EXISTS stock_snapshot (
    snapshot_date DATE NOT NULL,
    part_id VARCHAR NOT NULL REFERENCES parts_master(part_id),
    loc_id VARCHAR NOT NULL REFERENCES locations(loc_id),
    on_hand_svc INTEGER NOT NULL,
    on_hand_unsvc INTEGER NOT NULL,
    in_transit_po INTEGER NOT NULL,
    in_repair INTEGER NOT NULL,
    reserved_maint INTEGER NOT NULL,
    book_qty INTEGER NOT NULL,
    counted_qty INTEGER NOT NULL,
    PRIMARY KEY (snapshot_date, part_id, loc_id)
);

CREATE TABLE IF NOT EXISTS purchase_and_repair_orders (
    order_id VARCHAR PRIMARY KEY,
    order_type VARCHAR NOT NULL,         -- purchase_order, repair_order
    part_id VARCHAR NOT NULL REFERENCES parts_master(part_id),
    loc_id VARCHAR NOT NULL REFERENCES locations(loc_id),
    vendor_id VARCHAR NOT NULL,
    order_qty INTEGER NOT NULL,
    order_date DATE NOT NULL,
    promised_date DATE NOT NULL,
    actual_receipt_date DATE,
    status VARCHAR NOT NULL,             -- open, partial, overdue, closed
    unit_cost_usd DOUBLE NOT NULL
);

CREATE TABLE IF NOT EXISTS planning_recommendations (
    rec_id VARCHAR PRIMARY KEY,
    generated_at TIMESTAMP NOT NULL,
    part_id VARCHAR NOT NULL REFERENCES parts_master(part_id),
    loc_id VARCHAR NOT NULL REFERENCES locations(loc_id),
    action_type VARCHAR NOT NULL,        -- replenish_po, expedite, repair_escalation, transfer, surplus_buyback
    recommended_qty INTEGER NOT NULL,
    estimated_financial_impact_usd DOUBLE NOT NULL,
    shortage_risk_score DOUBLE NOT NULL,
    priority_score DOUBLE NOT NULL,
    rationale VARCHAR NOT NULL
);