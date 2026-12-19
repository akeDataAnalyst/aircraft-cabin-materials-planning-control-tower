"""Weekly cabin spare-part demand forecasting and rolling backtest evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing


CLASS_ENSEMBLE_WEIGHTS: dict[str, tuple[float, float, float]] = {
    # (ml_weight, ets_weight, seasonal_naive_weight)
    "rotable": (0.70, 0.10, 0.20),
    "bfe_ife": (0.65, 0.15, 0.20),
    "expendable": (0.50, 0.30, 0.20),
    "consumable": (0.45, 0.35, 0.20),
}
DEFAULT_ENSEMBLE_WEIGHTS: tuple[float, float, float] = (0.60, 0.20, 0.20)


def _prepare_weekly_series(
    usage_df: pd.DataFrame,
    fleet_df: pd.DataFrame | None = None,
    parts_df: pd.DataFrame | None = None,
    adjust_stockout_censoring: bool = True,
) -> pd.DataFrame:
    """Aggregate weekly demand per (part_id, loc_id, week_start_date) with optional censoring adjustment."""
    u = usage_df.copy()
    u["week_start_date"] = pd.to_datetime(u["week_start_date"])
    u["demand_qty"] = u["demand_qty"].astype(float)

    stockout_series = (
        u["stockout_flag"].astype(bool)
        if "stockout_flag" in u.columns
        else pd.Series(False, index=u.index)
    )
    u["_stockout_week"] = stockout_series
    u["_retrofit_events"] = (u["event_type"] == "retrofit_mod").astype(int) if "event_type" in u.columns else 0
    u["_heavy_check_events"] = (u["event_type"] == "heavy_check").astype(int) if "event_type" in u.columns else 0

    agg = (
        u.groupby(["part_id", "loc_id", "week_start_date"], as_index=False)
        .agg(
            observed_demand=("demand_qty", "sum"),
            any_stockout=("_stockout_week", "max"),
            retrofit_events=("_retrofit_events", "sum"),
            heavy_check_events=("_heavy_check_events", "sum"),
        )
        .sort_values(["part_id", "loc_id", "week_start_date"])
        .reset_index(drop=True)
    )

    if adjust_stockout_censoring:
        uncensored_vals: list[float] = []
        for _, grp in agg.groupby(["part_id", "loc_id"], sort=False):
            vals = grp["observed_demand"].to_numpy(dtype=float)
            so = grp["any_stockout"].to_numpy(dtype=bool)
            out = vals.copy()
            for i in range(len(vals)):
                if so[i] and vals[i] == 0.0:
                    prior_window = vals[max(0, i - 8) : i]
                    prior_so = so[max(0, i - 8) : i]
                    valid_prior = prior_window[~prior_so]
                    if len(valid_prior) > 0:
                        out[i] = float(np.median(valid_prior))
            uncensored_vals.extend(out.tolist())
        agg["adjusted_demand"] = uncensored_vals
    else:
        agg["adjusted_demand"] = agg["observed_demand"]

    if fleet_df is not None and not fleet_df.empty:
        fl = fleet_df.copy()
        fl["week_start_date"] = pd.to_datetime(fl["week_start_date"])
        fl_grp = (
            fl.groupby(["loc_id", "week_start_date"], as_index=False)[
                ["active_cabin_aircraft", "heavy_checks_scheduled", "retrofit_aircraft_count"]
            ]
            .sum()
        )
        agg = agg.merge(fl_grp, on=["loc_id", "week_start_date"], how="left")
    else:
        agg["active_cabin_aircraft"] = 10.0
        agg["heavy_checks_scheduled"] = 0.0
        agg["retrofit_aircraft_count"] = 0.0

    for col in ["active_cabin_aircraft", "heavy_checks_scheduled", "retrofit_aircraft_count"]:
        agg[col] = agg[col].fillna(0.0)

    if parts_df is not None and not parts_df.empty:
        p_cols = [
            c
            for c in ["part_id", "part_class", "cabin_zone", "criticality_tier", "spare_per_aircraft"]
            if c in parts_df.columns
        ]
        agg = agg.merge(parts_df[p_cols].drop_duplicates("part_id"), on="part_id", how="left")

    return agg


def _tsb_intermittent_forecast(y: np.ndarray, horizon: int, alpha: float = 0.20, beta: float = 0.15) -> np.ndarray:
    """Teunter-Syntetos-Babai (TSB) style intermittent demand forecast for sparse cabin series."""
    if len(y) == 0:
        return np.zeros(horizon, dtype=float)
    z_hat = float(y[0])
    p_hat = 1.0 if y[0] > 0 else 0.35
    for val in y[1:]:
        occ = 1.0 if val > 0 else 0.0
        p_hat = p_hat + beta * (occ - p_hat)
        if val > 0:
            z_hat = z_hat + alpha * (float(val) - z_hat)
    pred = max(0.0, z_hat * p_hat)
    # Damp slightly toward recent 8-week mean to prevent runaway drift
    recent_cap = max(float(np.mean(y[-min(len(y), 8) :])) * 1.25, 0.0)
    pred = min(pred, recent_cap) if recent_cap > 0 else pred
    return np.full(horizon, pred, dtype=float)


def _forecast_series_ets_and_seasonal(y: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Return seasonal naive and sparsity-gated ETS forecasts for horizon steps."""
    n = len(y)
    if n == 0:
        zeros = np.zeros(horizon, dtype=float)
        return zeros, zeros

    nonzero_ratio = float(np.mean(y > 0))
    mean_val = float(np.mean(y))
    roll4_mean = float(np.mean(y[-min(n, 4) :]))

    # Seasonal naive with 4-week cycle, damped by occurrence probability for sparse series
    season_len = 4
    if n >= season_len:
        seasonal_pattern = y[-season_len:]
        raw_snaive = np.array([seasonal_pattern[h % season_len] for h in range(horizon)], dtype=float)
    else:
        raw_snaive = np.full(horizon, float(y[-1]), dtype=float)

    if nonzero_ratio < 0.45:
        snaive = 0.65 * raw_snaive + 0.35 * _tsb_intermittent_forecast(y, horizon)
    else:
        snaive = raw_snaive

    # Sparsity-gated ETS: only fit additive 4-week seasonality on dense, non-degenerate series
    use_seasonal_ets = (n >= 16) and (nonzero_ratio >= 0.55) and (float(np.std(y)) > 1e-6)
    if use_seasonal_ets:
        try:
            model = ExponentialSmoothing(
                y,
                trend="add",
                damped_trend=True,
                seasonal="add",
                seasonal_periods=4,
                initialization_method="estimated",
            )
            fit = model.fit(optimized=True)
            ets = np.asarray(fit.forecast(horizon), dtype=float)
            # Guard against extreme seasonal spikes relative to recent mean
            upper_bound = max(roll4_mean * 2.0, mean_val * 1.75, 0.5)
            ets = np.clip(ets, 0.0, upper_bound)
        except Exception:
            ets = _tsb_intermittent_forecast(y, horizon)
    elif n >= 6 and nonzero_ratio >= 0.30:
        try:
            model = ExponentialSmoothing(
                y,
                trend=None,
                seasonal=None,
                initialization_method="estimated",
            )
            fit = model.fit(smoothing_level=0.25, optimized=False)
            ets = np.asarray(fit.forecast(horizon), dtype=float)
        except Exception:
            ets = _tsb_intermittent_forecast(y, horizon)
    else:
        ets = _tsb_intermittent_forecast(y, horizon)

    return np.clip(snaive, 0.0, None), np.clip(ets, 0.0, None)


def compute_wmape_weights_from_backtest(backtest_df: pd.DataFrame) -> tuple[float, float, float]:
    """Compute inverse-WMAPE ensemble weights (ml, ets, seasonal_naive) from backtest summary."""
    if backtest_df is None or backtest_df.empty:
        return DEFAULT_ENSEMBLE_WEIGHTS

    models = ["ml", "ets", "seasonal_naive"]
    inv_scores: list[float] = []
    for m in models:
        sub = backtest_df[backtest_df["model"] == m]
        if sub.empty:
            inv_scores.append(0.1)
            continue
        wmape = float(sub["wmape"].mean())
        inv_scores.append(1.0 / max(wmape, 0.05))

    total = sum(inv_scores)
    if total <= 0:
        return DEFAULT_ENSEMBLE_WEIGHTS
    w_ml, w_ets, w_sn = (s / total for s in inv_scores)
    return (round(w_ml, 4), round(w_ets, 4), round(w_sn, 4))


def generate_forecasts(
    usage_df: pd.DataFrame,
    fleet_df: pd.DataFrame | None = None,
    parts_df: pd.DataFrame | None = None,
    horizon_weeks: int = 4,
    adjust_stockout_censoring: bool = True,
    random_state: int = 42,
    ensemble_mode: str = "class_aware",
    wmape_weights: tuple[float, float, float] | None = None,
) -> pd.DataFrame:
    """Generate multi-method weekly cabin demand forecasts for the next `horizon_weeks`.

    ensemble_mode options:
      - 'class_aware': Uses part_class weights (ML-heavy for rotables/BFE-IFE, balanced for consumables).
      - 'wmape_aware': Uses caller-supplied `wmape_weights` (ml, ets, seasonal_naive) or defaults.
      - 'fixed': Uses legacy 0.45 ML / 0.35 ETS / 0.20 seasonal_naive weights.
    """
    horizon = max(1, int(horizon_weeks))
    panel = _prepare_weekly_series(
        usage_df=usage_df,
        fleet_df=fleet_df,
        parts_df=parts_df,
        adjust_stockout_censoring=adjust_stockout_censoring,
    )

    if panel.empty:
        return pd.DataFrame(
            columns=[
                "part_id",
                "loc_id",
                "forecast_step",
                "target_week_start",
                "seasonal_naive_fcst",
                "ets_fcst",
                "ml_fcst",
                "ensemble_fcst",
                "avg_monthly_usage_est",
            ]
        )

    feat_df = panel.copy()
    grp_cols = ["part_id", "loc_id"]
    for lag in [1, 2, 4]:
        feat_df[f"lag_{lag}"] = feat_df.groupby(grp_cols)["adjusted_demand"].shift(lag)
    feat_df["roll_mean_4"] = (
        feat_df.groupby(grp_cols)["adjusted_demand"]
        .transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    )
    feat_df["roll_mean_8"] = (
        feat_df.groupby(grp_cols)["adjusted_demand"]
        .transform(lambda s: s.shift(1).rolling(8, min_periods=1).mean())
    )
    feat_df["week_of_year"] = feat_df["week_start_date"].dt.isocalendar().week.astype(int)

    feature_cols = [
        "lag_1",
        "lag_2",
        "lag_4",
        "roll_mean_4",
        "roll_mean_8",
        "week_of_year",
        "active_cabin_aircraft",
        "heavy_checks_scheduled",
        "retrofit_aircraft_count",
    ]

    train_df = feat_df.dropna(subset=["lag_1", "roll_mean_4"]).copy()
    ml_model: HistGradientBoostingRegressor | None = None
    if len(train_df) >= 50:
        X_train = train_df[feature_cols].fillna(0.0).to_numpy(dtype=float)
        y_train = train_df["adjusted_demand"].to_numpy(dtype=float)
        ml_model = HistGradientBoostingRegressor(
            max_depth=5,
            learning_rate=0.06,
            max_iter=120,
            min_samples_leaf=15,
            random_state=random_state,
        )
        ml_model.fit(X_train, y_train)

    future_fleet_map: dict[tuple[str, pd.Timestamp], tuple[float, float, float]] = {}
    if fleet_df is not None and not fleet_df.empty:
        fl = fleet_df.copy()
        fl["week_start_date"] = pd.to_datetime(fl["week_start_date"])
        for _, r in fl.iterrows():
            future_fleet_map[(str(r["loc_id"]), r["week_start_date"])] = (
                float(r.get("active_cabin_aircraft", 0.0)),
                float(r.get("heavy_checks_scheduled", 0.0)),
                float(r.get("retrofit_aircraft_count", 0.0)),
            )

    rows: list[dict[str, Any]] = []
    for (part_id, loc_id), grp in panel.groupby(["part_id", "loc_id"], sort=False):
        grp = grp.sort_values("week_start_date").reset_index(drop=True)
        y_hist = grp["adjusted_demand"].to_numpy(dtype=float)
        last_dt = grp["week_start_date"].iloc[-1]
        part_class = str(grp["part_class"].iloc[0]) if "part_class" in grp.columns else ""

        if ensemble_mode == "fixed":
            w_ml, w_ets, w_sn = (0.45, 0.35, 0.20)
        elif ensemble_mode == "wmape_aware" and wmape_weights is not None:
            w_ml, w_ets, w_sn = wmape_weights
        else:
            w_ml, w_ets, w_sn = CLASS_ENSEMBLE_WEIGHTS.get(part_class, DEFAULT_ENSEMBLE_WEIGHTS)

        snaive_arr, ets_arr = _forecast_series_ets_and_seasonal(y_hist, horizon)

        history_buf = list(y_hist)
        last_ac = float(grp["active_cabin_aircraft"].iloc[-1])
        last_hc = float(grp["heavy_checks_scheduled"].iloc[-1])
        last_rt = float(grp["retrofit_aircraft_count"].iloc[-1])

        for step in range(1, horizon + 1):
            target_dt = last_dt + pd.Timedelta(weeks=step)
            f_ac, f_hc, f_rt = future_fleet_map.get(
                (str(loc_id), target_dt),
                (last_ac, last_hc, last_rt),
            )
            lag1 = history_buf[-1] if len(history_buf) >= 1 else 0.0
            lag2 = history_buf[-2] if len(history_buf) >= 2 else lag1
            lag4 = history_buf[-4] if len(history_buf) >= 4 else lag2
            rm4 = float(np.mean(history_buf[-4:])) if len(history_buf) >= 1 else 0.0
            rm8 = float(np.mean(history_buf[-8:])) if len(history_buf) >= 1 else 0.0
            woy = int(target_dt.isocalendar().week)

            if ml_model is not None:
                x_row = np.array(
                    [[lag1, lag2, lag4, rm4, rm8, woy, f_ac, f_hc, f_rt]],
                    dtype=float,
                )
                ml_pred = float(max(0.0, ml_model.predict(x_row)[0]))
            else:
                ml_pred = float(ets_arr[step - 1])

            sn_val = float(snaive_arr[step - 1])
            ets_val = float(ets_arr[step - 1])
            ens_val = round(w_ml * ml_pred + w_ets * ets_val + w_sn * sn_val, 3)
            amu_est = round(ens_val * (30.4375 / 7.0), 3)

            rows.append(
                {
                    "part_id": part_id,
                    "loc_id": loc_id,
                    "forecast_step": step,
                    "target_week_start": target_dt.date(),
                    "seasonal_naive_fcst": round(sn_val, 3),
                    "ets_fcst": round(ets_val, 3),
                    "ml_fcst": round(ml_pred, 3),
                    "ensemble_fcst": ens_val,
                    "avg_monthly_usage_est": amu_est,
                }
            )
            history_buf.append(ens_val)

    return pd.DataFrame(rows)


def evaluate_rolling_backtest(
    usage_df: pd.DataFrame,
    fleet_df: pd.DataFrame | None = None,
    parts_df: pd.DataFrame | None = None,
    horizon_weeks: int = 4,
    num_origins: int = 8,
    step_weeks: int = 2,
    adjust_stockout_censoring: bool = True,
    ensemble_mode: str = "class_aware",
) -> pd.DataFrame:
    """Run rolling-origin backtests and return WMAPE and forecast bias by model."""
    horizon = max(1, int(horizon_weeks))
    panel = _prepare_weekly_series(
        usage_df=usage_df,
        fleet_df=fleet_df,
        parts_df=parts_df,
        adjust_stockout_censoring=adjust_stockout_censoring,
    )
    unique_weeks = sorted(panel["week_start_date"].unique())
    if len(unique_weeks) < horizon + 12:
        return pd.DataFrame(
            columns=["model", "horizon_weeks", "num_evaluations", "total_actual", "total_forecast", "wmape", "bias_pct"]
        )

    origin_indices: list[int] = []
    max_origin_idx = len(unique_weeks) - horizon - 1
    min_origin_idx = max(11, max_origin_idx - (num_origins - 1) * step_weeks)
    for idx in range(min_origin_idx, max_origin_idx + 1, step_weeks):
        origin_indices.append(idx)

    model_cols = ["seasonal_naive_fcst", "ets_fcst", "ml_fcst", "ensemble_fcst"]
    actuals_by_model: dict[str, list[float]] = {m: [] for m in model_cols}
    preds_by_model: dict[str, list[float]] = {m: [] for m in model_cols}

    for o_idx in origin_indices:
        cutoff_dt = unique_weeks[o_idx]
        target_dates = set(unique_weeks[o_idx + 1 : o_idx + 1 + horizon])

        hist_usage = usage_df[pd.to_datetime(usage_df["week_start_date"]) <= cutoff_dt].copy()
        actual_slice = panel[panel["week_start_date"].isin(target_dates)][
            ["part_id", "loc_id", "week_start_date", "observed_demand"]
        ].copy()
        actual_slice["target_week_start"] = actual_slice["week_start_date"].dt.date

        fcst_df = generate_forecasts(
            usage_df=hist_usage,
            fleet_df=fleet_df,
            parts_df=parts_df,
            horizon_weeks=horizon,
            adjust_stockout_censoring=adjust_stockout_censoring,
            ensemble_mode=ensemble_mode,
        )
        merged = fcst_df.merge(
            actual_slice[["part_id", "loc_id", "target_week_start", "observed_demand"]],
            on=["part_id", "loc_id", "target_week_start"],
            how="inner",
        )
        for m in model_cols:
            actuals_by_model[m].extend(merged["observed_demand"].astype(float).tolist())
            preds_by_model[m].extend(merged[m].astype(float).tolist())

    summary_rows: list[dict[str, Any]] = []
    for m in model_cols:
        act = np.array(actuals_by_model[m], dtype=float)
        prd = np.array(preds_by_model[m], dtype=float)
        total_act = float(np.sum(act))
        total_prd = float(np.sum(prd))
        abs_err = float(np.sum(np.abs(act - prd)))
        signed_err = float(np.sum(prd - act))

        wmape = round(abs_err / total_act, 4) if total_act > 0 else 0.0
        bias_pct = round(signed_err / total_act, 4) if total_act > 0 else 0.0
        summary_rows.append(
            {
                "model": m.replace("_fcst", ""),
                "horizon_weeks": horizon,
                "num_evaluations": int(len(act)),
                "total_actual": round(total_act, 2),
                "total_forecast": round(total_prd, 2),
                "wmape": wmape,
                "bias_pct": bias_pct,
            }
        )

    return pd.DataFrame(summary_rows).sort_values("wmape", ascending=True).reset_index(drop=True)