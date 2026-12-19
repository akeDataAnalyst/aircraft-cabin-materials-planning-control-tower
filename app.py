"""Materials Planning & Inventory Control Tower."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.forecasting.demand_forecaster import generate_forecasts
from src.inventory.inventory_controls import compute_inventory_controls
from src.optimization.network_allocator import recommend_network_transfers
from src.provisioning.retrofit_provisioning import compute_retrofit_provisioning
from src.recommendations.action_ranker import build_ranked_action_queue
from src.rotables.rotable_float import compute_rotable_float_health
from src.suppliers.supplier_scorecard import compute_supplier_scorecard

CONFIG_DIR = PROJECT_ROOT / "config"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

WORKSPACES = [
    "Executive Overview",
    "Demand & Backtests",
    "Inventory & Buybacks",
    "Rotables & Repairs",
    "Supplier SLA Scorecard",
    "Network Pooling & Queue",
]

st.set_page_config(
    page_title="Cabin Materials Control Tower",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top right, #111b30 0%, #0b101b 55%, #080c14 100%);
            color: #e2e8f0;
        }
        .main .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2.2rem;
            max-width: 1380px;
        }
        .ct-header {
            background: linear-gradient(135deg, rgba(20, 31, 52, 0.95), rgba(14, 22, 38, 0.92));
            border: 1px solid #263654;
            border-left: 4px solid #38bdf8;
            border-radius: 12px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1.1rem;
        }
        .ct-title {
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #f8fafc;
            margin: 0;
        }
        .ct-sub {
            color: #94a3b8;
            font-size: 0.9rem;
            margin-top: 0.25rem;
        }
        .ct-pill {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            margin-right: 0.45rem;
            border: 1px solid #334155;
            background: #0f172a;
            color: #cbd5e1;
        }
        .ct-pill-inlet {
            border-color: rgba(16, 185, 129, 0.45);
            background: rgba(16, 185, 129, 0.14);
            color: #6ee7b7;
        }
        .ct-pill-outlet {
            border-color: rgba(245, 158, 11, 0.45);
            background: rgba(245, 158, 11, 0.14);
            color: #fcd34d;
        }
        .stMetric {
            background: linear-gradient(180deg, rgba(19, 29, 49, 0.92), rgba(13, 20, 35, 0.92));
            border: 1px solid #253552;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            box-shadow: 0 8px 20px rgba(0, 0, 0, 0.22);
        }
        .stMetric label { color: #94a3b8 !important; font-size: 0.78rem !important; }
        .stMetric [data-testid="stMetricValue"] { color: #f8fafc !important; font-weight: 700 !important; }
        div[data-testid="stSidebar"] {
            background: #0d1320;
            border-right: 1px solid #1e293b;
        }
        .ct-footer {
            margin-top: 2.6rem;
            padding-top: 0.85rem;
            border-top: 1px solid #1e293b;
            color: #64748b;
            font-size: 0.82rem;
            display: flex;
            justify-content: space-between;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_yaml_configs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    def _read(name: str) -> dict[str, Any]:
        p = CONFIG_DIR / name
        if not p.exists():
            return {}
        with p.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    return (
        _read("planning_parameters.yaml"),
        _read("inventory_policies.yaml"),
        _read("locations.yaml"),
    )


@st.cache_data(show_spinner=False)
def load_parquet(filename: str) -> pd.DataFrame:
    path = PROCESSED_DIR / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path, engine="pyarrow")


def safe_df_config(df: pd.DataFrame, max_height: int = 420) -> dict[str, Any]:
    return {"use_container_width": True, "hide_index": True, "height": max_height}


def style_fig(fig: Any, height: int = 360) -> Any:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
        font={"color": "#e2e8f0", "size": 12},
        height=height,
        margin={"l": 16, "r": 16, "t": 44, "b": 16},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
    )
    return fig


@st.cache_data(show_spinner=False)
def build_control_tower_data(
    planning_cfg: dict[str, Any],
    inventory_cfg: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    parts_df = load_parquet("parts_master_clean.parquet")
    locs_df = load_parquet("locations_clean.parquet")
    snap_df = load_parquet("stock_snapshot_clean.parquet")
    orders_df = load_parquet("purchase_and_repair_orders_clean.parquet")
    fleet_df = load_parquet("fleet_maintenance_schedule_clean.parquet")
    usage_df = load_parquet("usage_and_events_clean.parquet")

    fcst_df = load_parquet("demand_forecasts_13w.parquet")
    if fcst_df.empty and not usage_df.empty and not parts_df.empty:
        fcst_df = generate_forecasts(
            usage_df=usage_df,
            fleet_df=fleet_df if not fleet_df.empty else None,
            parts_df=parts_df,
            horizon_weeks=13,
        )

    backtest_df = load_parquet("forecast_backtest_summary.parquet")

    inv_df = load_parquet("inventory_controls_latest.parquet")
    if inv_df.empty and not snap_df.empty and not parts_df.empty and not fcst_df.empty:
        inv_df = compute_inventory_controls(
            parts_df=parts_df,
            locations_df=locs_df,
            stock_snapshot_df=snap_df,
            forecasts_df=fcst_df,
            orders_df=orders_df if not orders_df.empty else None,
            planning_cfg=planning_cfg,
            inventory_cfg=inventory_cfg,
            forecast_col="ml_fcst",
        )

    rot_df = load_parquet("rotable_float_health.parquet")
    if rot_df.empty and not snap_df.empty and not parts_df.empty:
        rot_df = compute_rotable_float_health(
            parts_df=parts_df,
            locations_df=locs_df,
            stock_snapshot_df=snap_df,
            forecasts_df=fcst_df if not fcst_df.empty else None,
            orders_df=orders_df if not orders_df.empty else None,
            planning_cfg=planning_cfg,
            forecast_col="ml_fcst",
        )

    prov_df = load_parquet("retrofit_provisioning_plan.parquet")
    if prov_df.empty and not parts_df.empty and not fleet_df.empty and not snap_df.empty:
        prov_df = compute_retrofit_provisioning(
            parts_df=parts_df,
            locations_df=locs_df,
            fleet_schedule_df=fleet_df,
            stock_snapshot_df=snap_df,
            planning_cfg=planning_cfg,
            inventory_cfg=inventory_cfg,
        )

    sup_df = load_parquet("supplier_scorecard.parquet")
    if sup_df.empty and not orders_df.empty:
        sup_df = compute_supplier_scorecard(
            orders_df=orders_df,
            parts_df=parts_df if not parts_df.empty else None,
            planning_cfg=planning_cfg,
        )

    xfer_df = load_parquet("network_transfer_recommendations.parquet")
    queue_df = load_parquet("action_queue_ranked.parquet")

    return {
        "parts": parts_df,
        "locations": locs_df,
        "snapshot": snap_df,
        "orders": orders_df,
        "forecasts": fcst_df,
        "backtest": backtest_df,
        "inventory": inv_df,
        "rotables": rot_df,
        "provisioning": prov_df,
        "suppliers": sup_df,
        "transfers": xfer_df,
        "queue": queue_df,
    }


def render_flow_buttons(state_key: str = "flow_mode") -> str:
    """Render compact Inlet / Outlet / All Flows action buttons in the main workspace."""
    if state_key not in st.session_state:
        st.session_state[state_key] = "All Flows"

    b1, b2, b3, b_spacer = st.columns([1.2, 1.3, 1.3, 4.2])
    with b1:
        if st.button("All Flows", key=f"{state_key}_all", use_container_width=True):
            st.session_state[state_key] = "All Flows"
    with b2:
        if st.button("Inlet (Supply)", key=f"{state_key}_inlet", use_container_width=True):
            st.session_state[state_key] = "Inlet (Supply)"
    with b3:
        if st.button("Outlet (Demand)", key=f"{state_key}_outlet", use_container_width=True):
            st.session_state[state_key] = "Outlet (Demand)"
    with b_spacer:
        mode = st.session_state[state_key]
        pill_cls = (
            "ct-pill-inlet"
            if "Inlet" in mode
            else "ct-pill-outlet"
            if "Outlet" in mode
            else ""
        )
        st.markdown(
            f'<div style="padding-top:0.35rem;"><span class="ct-pill {pill_cls}">Active Flow: {mode}</span></div>',
            unsafe_allow_html=True,
        )
    return st.session_state[state_key]


def main() -> None:
    planning_cfg, inventory_cfg, _ = load_yaml_configs()
    data = build_control_tower_data(planning_cfg, inventory_cfg)

    if "workspace_page" not in st.session_state:
        st.session_state["workspace_page"] = WORKSPACES[0]

    st.sidebar.markdown("### Control Tower")
    for label in WORKSPACES:
        is_active = st.session_state["workspace_page"] == label
        if st.sidebar.button(
            f"{'▸ ' if is_active else ''}{label}",
            key=f"nav_{label}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            st.session_state["workspace_page"] = label
            st.rerun()

    page = st.session_state["workspace_page"]

    st.sidebar.divider()
    st.sidebar.markdown("### Filters & Controls")

    inv_df = data["inventory"]
    all_classes = (
        sorted(inv_df["part_class"].dropna().unique().tolist())
        if not inv_df.empty and "part_class" in inv_df.columns
        else []
    )
    all_locs = (
        sorted(inv_df["loc_id"].dropna().unique().tolist())
        if not inv_df.empty and "loc_id" in inv_df.columns
        else []
    )

    if st.sidebar.button("Reset Filters", use_container_width=True):
        st.session_state.pop("filter_classes", None)
        st.session_state.pop("filter_locs", None)
        st.session_state["flow_mode"] = "All Flows"
        st.rerun()

    selected_classes = st.sidebar.multiselect(
        "Part Class",
        all_classes,
        default=st.session_state.get("filter_classes", all_classes),
        key="filter_classes",
    )
    selected_locs = st.sidebar.multiselect(
        "Station / Hub",
        all_locs,
        default=st.session_state.get("filter_locs", all_locs),
        key="filter_locs",
    )

    forecast_driver = st.sidebar.selectbox(
        "Forecast Driver",
        options=["ml_fcst", "ensemble_fcst"],
        index=0,
        help="ml_fcst led rolling-origin WMAPE and bias across 1-, 4-, and 8-week backtests.",
    )
    hub_reserve_ratio = st.sidebar.slider(
        "HUB-MAIN Reserve Ratio",
        min_value=0.30,
        max_value=0.90,
        value=0.65,
        step=0.05,
    )

    def _filter_loc_class(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        out = df.copy()
        if selected_classes and "part_class" in out.columns:
            out = out[out["part_class"].isin(selected_classes)]
        if selected_locs and "loc_id" in out.columns:
            out = out[out["loc_id"].isin(selected_locs)]
        return out

    inv_f = _filter_loc_class(data["inventory"])
    rot_f = _filter_loc_class(data["rotables"])
    fcst_f = _filter_loc_class(data["forecasts"])
    prov_f = _filter_loc_class(data["provisioning"])
    sup_df = data["suppliers"]

    if not data["parts"].empty and not data["snapshot"].empty:
        transfers_live = recommend_network_transfers(
            parts_df=data["parts"],
            locations_df=data["locations"],
            stock_snapshot_df=data["snapshot"],
            forecasts_df=data["forecasts"] if not data["forecasts"].empty else None,
            inventory_controls_df=data["inventory"] if not data["inventory"].empty else None,
            rotable_float_df=data["rotables"] if not data["rotables"].empty else None,
            planning_cfg=planning_cfg,
            forecast_col=forecast_driver,
            hub_id="HUB-MAIN",
            hub_min_reserve_ratio=float(hub_reserve_ratio),
        )
        if selected_locs and not transfers_live.empty:
            transfers_live = transfers_live[transfers_live["target_loc_id"].isin(selected_locs)]
    else:
        transfers_live = data["transfers"]

    queue_live = build_ranked_action_queue(
        inventory_controls_df=inv_f if not inv_f.empty else None,
        rotable_float_df=rot_f if not rot_f.empty else None,
        transfers_df=transfers_live if not transfers_live.empty else None,
        provisioning_df=prov_f if not prov_f.empty else None,
        supplier_scorecard_df=sup_df if not sup_df.empty else None,
        top_n=75,
    )

    st.markdown(
        f"""
        <div class="ct-header">
            <div class="ct-title">Aircraft Cabin Materials Planning &amp; Inventory Control Tower</div>
            <div class="ct-sub">
                Hub-and-spoke MRO operations (<code>HUB-MAIN</code> + 5 outstations) · Active Workspace: <strong>{page}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    flow_mode = render_flow_buttons("flow_mode")

    if page == "Executive Overview":
        c1, c2, c3, c4, c5 = st.columns(5)
        stock_val = float(inv_f["stock_value_usd"].sum()) if not inv_f.empty else 0.0
        buyback_val = float(inv_f["estimated_buyback_recovery_usd"].sum()) if not inv_f.empty else 0.0
        wip_val = float(rot_f["repair_wip_value_usd"].sum()) if not rot_f.empty else 0.0
        crit_disc = int(inv_f["critical_discrepancy_flag"].sum()) if not inv_f.empty else 0
        xfer_units = int(transfers_live["transfer_qty"].sum()) if not transfers_live.empty else 0

        c1.metric("Stock Value", f"${stock_val:,.0f}")
        c2.metric("Buyback Recovery", f"${buyback_val:,.0f}")
        c3.metric("Repair WIP", f"${wip_val:,.0f}")
        c4.metric("Critical Audits", f"{crit_disc}")
        c5.metric("Pooled Transfer Units", f"{xfer_units}")

        view_queue = queue_live.copy()
        if not view_queue.empty and "action_type" in view_queue.columns:
            if flow_mode == "Inlet (Supply)":
                view_queue = view_queue[
                    view_queue["action_type"].isin(
                        ["REPLENISH_PO", "EXPEDITE_REPAIR", "RETROFIT_PROVISION_PO", "VENDOR_SLA_REVIEW"]
                    )
                ]
            elif flow_mode == "Outlet (Demand)":
                view_queue = view_queue[
                    view_queue["action_type"].isin(["HUB_TRANSFER", "SURPLUS_BUYBACK", "CYCLE_COUNT_AUDIT"])
                ]

        st.subheader("Top Priority Action Queue")
        if view_queue.empty:
            st.info("No queued actions match the active flow and filters.")
        else:
            st.dataframe(view_queue.head(25), **safe_df_config(view_queue, max_height=430))
            st.download_button(
                "Download Ranked Action Queue (CSV)",
                data=view_queue.to_csv(index=False).encode("utf-8"),
                file_name="control_tower_action_queue.csv",
                mime="text/csv",
            )

    elif page == "Demand & Backtests":
        bt_df = data["backtest"]
        if not bt_df.empty:
            st.subheader("Rolling-Origin Backtest Summary")
            st.dataframe(bt_df, **safe_df_config(bt_df, max_height=320))
            fig_bt = px.bar(
                bt_df,
                x="model",
                y="wmape",
                color="horizon_weeks",
                barmode="group",
                title="WMAPE by Forecast Model and Horizon",
            )
            st.plotly_chart(style_fig(fig_bt), use_container_width=True)

        st.subheader(f"13-Week Forward Forecast ({forecast_driver})")
        if not fcst_f.empty and forecast_driver in fcst_f.columns:
            curve = (
                fcst_f.groupby(["target_week_start", "loc_id"], as_index=False)[forecast_driver]
                .sum()
            )
            fig_fc = px.line(
                curve,
                x="target_week_start",
                y=forecast_driver,
                color="loc_id",
                title="Weekly Outlet Forecast Trajectory by Station",
            )
            st.plotly_chart(style_fig(fig_fc), use_container_width=True)
            st.dataframe(fcst_f.head(100), **safe_df_config(fcst_f, max_height=320))
        else:
            st.warning("Demand forecast artifact is unavailable.")

    elif page == "Inventory & Buybacks":
        if inv_f.empty:
            st.warning("No inventory control rows match the active filters.")
        else:
            inv_view = inv_f.copy()
            if flow_mode == "Inlet (Supply)":
                inv_view = inv_view[
                    (inv_view["suggested_order_qty"] > 0)
                    | (inv_view["in_transit_po"] > 0)
                    | (inv_view["in_repair"] > 0)
                ]
            elif flow_mode == "Outlet (Demand)":
                inv_view = inv_view[
                    (inv_view["surplus_flag"])
                    | (inv_view["buyback_eligible_flag"])
                    | (inv_view["reserved_maint"] > 0)
                ]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Reorder Triggers", int((inv_f["suggested_order_qty"] > 0).sum()))
            c2.metric("In-Transit PO Units", int(inv_f["in_transit_po"].sum()) if "in_transit_po" in inv_f.columns else 0)
            c3.metric("Surplus Lines", int(inv_f["surplus_flag"].sum()))
            c4.metric("Buyback Eligible", int(inv_f["buyback_eligible_flag"].sum()))

            fig_moc = px.box(
                inv_f,
                x="part_class",
                y="moc_total_months",
                color="part_class",
                title="Total Months of Coverage (MOC) by Part Class",
            )
            st.plotly_chart(style_fig(fig_moc), use_container_width=True)

            cols = [
                "loc_id",
                "part_id",
                "part_number",
                "part_class",
                "amu_est",
                "safety_stock_units",
                "reorder_point_units",
                "eoq_units",
                "in_transit_po",
                "reserved_maint",
                "inventory_position_qty",
                "suggested_order_qty",
                "moc_total_months",
                "surplus_flag",
                "buyback_eligible_flag",
                "estimated_buyback_recovery_usd",
                "count_variance_qty",
                "critical_discrepancy_flag",
            ]
            existing_cols = [c for c in cols if c in inv_view.columns]
            st.dataframe(inv_view[existing_cols], **safe_df_config(inv_view, max_height=460))

    elif page == "Rotables & Repairs":
        if rot_f.empty:
            st.warning("No rotable/BFE-IFE rows match the active filters.")
        else:
            rot_view = rot_f.copy()
            if flow_mode == "Inlet (Supply)":
                rot_view = rot_view[(rot_view["in_repair"] > 0) | (rot_view["open_repair_orders"] > 0)]
            elif flow_mode == "Outlet (Demand)":
                rot_view = rot_view[(rot_view["pooling_candidate_flag"]) | (rot_view["fcst_weekly_demand"] > 0)]

            loc_wip = (
                rot_f.groupby(["loc_id", "loc_type"], as_index=False)
                .agg(
                    repair_wip_usd=("repair_wip_value_usd", "sum"),
                    overdue_repairs=("overdue_repair_orders", "sum"),
                    avg_float_ratio=("serviceable_float_ratio", "mean"),
                )
            )
            fig_wip = px.bar(
                loc_wip,
                x="loc_id",
                y="repair_wip_usd",
                color="loc_type",
                title="Repair WIP Value by Location (USD)",
            )
            st.plotly_chart(style_fig(fig_wip), use_container_width=True)
            st.dataframe(rot_view, **safe_df_config(rot_view, max_height=440))

    elif page == "Supplier SLA Scorecard":
        if sup_df.empty:
            st.warning("Supplier scorecard data is unavailable.")
        else:
            sup_view = sup_df.copy()
            if flow_mode == "Inlet (Supply)":
                sup_view = sup_view[sup_view["order_type"] == "purchase_order"]
            elif flow_mode == "Outlet (Demand)":
                sup_view = sup_view[sup_view["order_type"] == "repair_order"]

            fig_sla = px.bar(
                sup_view if not sup_view.empty else sup_df,
                x="vendor_id",
                y="sla_score",
                color="sla_tier",
                facet_col="order_type",
                title="Vendor SLA Score by Order Type",
            )
            st.plotly_chart(style_fig(fig_sla), use_container_width=True)
            st.dataframe(sup_view if not sup_view.empty else sup_df, **safe_df_config(sup_df, max_height=440))

    elif page == "Network Pooling & Queue":
        st.subheader(
            f"Hub-to-Outstation Transfer Recommendations (Reserve Floor: {hub_reserve_ratio:.0%})"
        )
        if transfers_live.empty:
            st.info("No transfers recommended under the current reserve floor and filters.")
        else:
            st.dataframe(transfers_live, **safe_df_config(transfers_live, max_height=340))

        st.subheader("Unified Ranked Action Queue")
        if not queue_live.empty:
            st.dataframe(queue_live, **safe_df_config(queue_live, max_height=380))

    st.markdown(
        '<div class="ct-footer">'
        "<span>Material Planner | Supply Chain Data Analyst</span>"
        "<span>Aklilu Abera</span>"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
