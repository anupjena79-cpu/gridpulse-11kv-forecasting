"""Masked 11kV feeder meter imputation, behavioral profiling, and 15-min Ridge forecaster."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import numpy as np

from backend.ml_models import FastGBRT15m, train_global_cnn_fleet

SLOTS_PER_DAY = 96
SLOTS_PER_WEEK = SLOTS_PER_DAY * 7  # 672


def detect_and_impute_masked(
    masked_kw: np.ndarray,
    timestamps: list[str],
    true_kw: np.ndarray | None = None,
) -> dict[str, Any]:
    """Detect missing/corrupted/frozen meter slots and impute them using seasonal-local blending."""
    n = len(masked_kw)
    raw = masked_kw.astype(np.float64, copy=True)

    # 1. Detect explicit NaNs / negative values
    nan_mask = np.isnan(raw) | (raw < 0.0)

    # 2. Detect non-zero meter-freeze flatlines (>= 6 consecutive identical positive readings)
    freeze_mask = np.zeros(n, dtype=bool)
    run_start = 0
    for i in range(1, n + 1):
        same = (
            i < n
            and not nan_mask[i]
            and not nan_mask[i - 1]
            and raw[i] > 1.0
            and abs(raw[i] - raw[i - 1]) < 1e-6
        )
        if not same:
            run_len = i - run_start
            if run_len >= 6 and not nan_mask[run_start]:
                # Keep the first reading of the flatline, mark subsequent stalled readings as masked
                freeze_mask[run_start + 1 : i] = True
            run_start = i

    combined_mask = nan_mask | freeze_mask
    clean = raw.copy()
    clean[combined_mask] = np.nan

    # Parse timestamps for (dow, slot_of_day) grouping
    dts = [datetime.fromisoformat(ts) for ts in timestamps]
    dow = np.array([dt.weekday() for dt in dts], dtype=np.int32)
    slot_of_day = np.array([(dt.hour * 60 + dt.minute) // 15 for dt in dts], dtype=np.int32)

    valid_idx = ~combined_mask
    global_median = float(np.nanmedian(clean)) if np.any(valid_idx) else 1000.0

    # Seasonal (dow, slot_of_day) median template + pure slot_of_day fallback
    slot_median = np.full(SLOTS_PER_DAY, global_median, dtype=np.float64)
    for s in range(SLOTS_PER_DAY):
        vals = clean[(slot_of_day == s) & valid_idx]
        if len(vals) > 0:
            slot_median[s] = float(np.median(vals))

    dow_slot_median = np.zeros((7, SLOTS_PER_DAY), dtype=np.float64)
    for d in range(7):
        for s in range(SLOTS_PER_DAY):
            vals = clean[(dow == d) & (slot_of_day == s) & valid_idx]
            dow_slot_median[d, s] = float(np.median(vals)) if len(vals) > 0 else slot_median[s]

    # Local daily level ratio grouped by calendar date (captures summer/winter level drift cleanly)
    date_keys = [dt.date() for dt in dts]
    unique_dates: list[Any] = []
    date_to_didx: dict[Any, int] = {}
    day_idx = np.zeros(n, dtype=np.int32)
    for i, dk in enumerate(date_keys):
        if dk not in date_to_didx:
            date_to_didx[dk] = len(unique_dates)
            unique_dates.append(dk)
        day_idx[i] = date_to_didx[dk]

    n_days = len(unique_dates)
    daily_scale = np.ones(n_days, dtype=np.float64)
    for d_i in range(n_days):
        in_day = day_idx == d_i
        v_mask = in_day & valid_idx
        if np.sum(v_mask) >= 12:
            obs_mean = float(np.mean(clean[v_mask]))
            exp_mean = float(np.mean(dow_slot_median[dow[v_mask], slot_of_day[v_mask]]))
            if exp_mean > 1.0:
                daily_scale[d_i] = np.clip(obs_mean / exp_mean, 0.55, 1.65)
        elif d_i > 0:
            daily_scale[d_i] = daily_scale[d_i - 1]

    # Smooth daily_scale slightly (+/- 1 day) so isolated partial days don't spike
    if n_days >= 3:
        kernel = np.array([0.25, 0.5, 0.25])
        padded = np.pad(daily_scale, (1, 1), mode="edge")
        daily_scale = np.convolve(padded, kernel, mode="valid")

    # Seasonal baseline estimate for every slot
    seasonal_est = dow_slot_median[dow, slot_of_day] * daily_scale[day_idx]

    # Linear interpolation across valid readings for boundary-aware short-gap bridging
    valid_positions = np.flatnonzero(valid_idx)
    if len(valid_positions) >= 2:
        linear_est = np.interp(np.arange(n), valid_positions, clean[valid_positions])
    elif len(valid_positions) == 1:
        linear_est = np.full(n, clean[valid_positions[0]], dtype=np.float64)
    else:
        linear_est = seasonal_est.copy()

    # Blend seasonal template with linear bridge depending on distance to nearest valid slot
    imputed = clean.copy()
    masked_positions = np.flatnonzero(combined_mask)
    if len(masked_positions) > 0 and len(valid_positions) > 0:
        # Compute distance (in slots) to nearest valid observation
        right_idx = np.searchsorted(valid_positions, masked_positions, side="left")
        dist = np.full(len(masked_positions), 999, dtype=np.int32)
        has_right = right_idx < len(valid_positions)
        dist[has_right] = np.minimum(dist[has_right], valid_positions[right_idx[has_right]] - masked_positions[has_right])
        has_left = right_idx > 0
        dist[has_left] = np.minimum(dist[has_left], masked_positions[has_left] - valid_positions[right_idx[has_left] - 1])

        # Close to valid readings (dist <= 4 slots = 1h), give partial weight to linear bridge;
        # for wider gaps, rely heavily on the diurnal-seasonal template.
        w_linear = np.exp(-dist / 4.0) * 0.45
        imputed[masked_positions] = (
            w_linear * linear_est[masked_positions] + (1.0 - w_linear) * seasonal_est[masked_positions]
        )
    elif len(masked_positions) > 0:
        imputed[masked_positions] = seasonal_est[masked_positions]

    imputed = np.maximum(10.0, np.round(imputed, 2))

    imputation_metrics: dict[str, float | None] = {
        "imputation_mape": None,
        "imputation_rmse_kw": None,
    }
    if true_kw is not None and len(masked_positions) > 0:
        gt_vals = true_kw[masked_positions]
        pred_vals = imputed[masked_positions]
        denom = np.maximum(gt_vals, 50.0)
        imputation_metrics["imputation_mape"] = round(float(np.mean(np.abs(gt_vals - pred_vals) / denom) * 100.0), 2)
        imputation_metrics["imputation_rmse_kw"] = round(float(np.sqrt(np.mean((gt_vals - pred_vals) ** 2))), 2)

    return {
        "imputed_kw": imputed,
        "combined_mask": combined_mask,
        "nan_count": int(np.sum(nan_mask)),
        "freeze_count": int(np.sum(freeze_mask)),
        "masked_count": int(np.sum(combined_mask)),
        "masked_pct": round(float(np.mean(combined_mask) * 100.0), 2),
        "dts": dts,
        "dow": dow,
        "slot_of_day": slot_of_day,
        "imputation_metrics": imputation_metrics,
    }


def infer_feeder_profile(
    imputed_kw: np.ndarray,
    dow: np.ndarray,
    slot_of_day: np.ndarray,
    rated_kw: float,
) -> dict[str, Any]:
    """Infer consumer archetype and grid load statistics from anonymized meter telemetry."""
    mean_kw = float(np.mean(imputed_kw))
    peak_kw = float(np.max(imputed_kw))
    p95_kw = float(np.percentile(imputed_kw, 95))
    min_kw = float(np.min(imputed_kw))
    load_factor = mean_kw / max(peak_kw, 1.0)
    peak_to_avg = peak_kw / max(mean_kw, 1.0)

    # Intraday window means
    night_kw = float(np.mean(imputed_kw[(slot_of_day >= 0) & (slot_of_day < 20)]))       # 00:00 - 05:00
    morning_kw = float(np.mean(imputed_kw[(slot_of_day >= 24) & (slot_of_day < 38)]))    # 06:00 - 09:30
    midday_kw = float(np.mean(imputed_kw[(slot_of_day >= 40) & (slot_of_day < 68)]))     # 10:00 - 17:00
    evening_kw = float(np.mean(imputed_kw[(slot_of_day >= 72) & (slot_of_day < 90)]))    # 18:00 - 22:30

    wkday_mean = float(np.mean(imputed_kw[dow < 5])) if np.any(dow < 5) else mean_kw
    wkend_mean = float(np.mean(imputed_kw[dow >= 5])) if np.any(dow >= 5) else mean_kw
    weekend_delta_pct = ((wkend_mean - wkday_mean) / max(wkday_mean, 1.0)) * 100.0

    day_night_ratio = midday_kw / max(night_kw, 1.0)
    eve_midday_ratio = evening_kw / max(midday_kw, 1.0)
    max_ramp_kw = float(np.percentile(np.abs(np.diff(imputed_kw)), 99))

    # Heuristic classification from inferred telemetry signature
    if load_factor >= 0.72 and abs(weekend_delta_pct) < 12.0:
        tag = "Essential / Flat Baseload"
    elif weekend_delta_pct <= -25.0 and day_night_ratio >= 1.8:
        tag = "Commercial / IT Campus"
    elif weekend_delta_pct <= -15.0 and morning_kw > evening_kw * 1.1:
        tag = "Industrial Shift Load"
    elif night_kw > midday_kw * 0.95 and morning_kw > evening_kw * 1.15:
        tag = "Agricultural / Rostered Pump"
    elif eve_midday_ratio >= 1.18 and weekend_delta_pct >= 2.0:
        tag = "Residential / Evening Peak"
    elif eve_midday_ratio >= 1.05:
        tag = "Mixed Urban / Retail"
    else:
        tag = "Logistics / Cold Storage"

    slot_means = [float(np.mean(imputed_kw[slot_of_day == s])) for s in range(SLOTS_PER_DAY)]
    peak_slot_idx = int(np.argmax(slot_means))
    peak_hour_str = f"{(peak_slot_idx * 15) // 60:02d}:{(peak_slot_idx * 15) % 60:02d}"

    return {
        "inferred_archetype": tag,
        "mean_kw": round(mean_kw, 1),
        "peak_kw": round(peak_kw, 1),
        "p95_kw": round(p95_kw, 1),
        "min_kw": round(min_kw, 1),
        "load_factor": round(load_factor, 3),
        "peak_to_avg_ratio": round(peak_to_avg, 2),
        "weekend_delta_pct": round(weekend_delta_pct, 1),
        "max_15m_ramp_kw": round(max_ramp_kw, 1),
        "typical_peak_slot": peak_slot_idx,
        "typical_peak_time": peak_hour_str,
        "utilization_pct": round((p95_kw / max(rated_kw, 1.0)) * 100.0, 1),
        "typical_day_curve": [round(v, 1) for v in slot_means],
    }


def _build_design_matrix(
    indices: np.ndarray,
    dts: list[datetime],
    temp_c: np.ndarray,
    lag_1d: np.ndarray,
    lag_2d: np.ndarray,
    lag_7d: np.ndarray,
    prev_day_mean: np.ndarray,
    total_len: int,
) -> np.ndarray:
    """Build feature matrix for 15-minute Ridge demand regression."""
    n = len(indices)
    dow = np.array([dts[i].weekday() for i in range(n)], dtype=np.int32)
    slot = np.array([(dts[i].hour * 60 + dts[i].minute) // 15 for i in range(n)], dtype=np.int32)
    doy = np.array([dts[i].timetuple().tm_yday for i in range(n)], dtype=np.float64)
    is_wknd = (dow >= 5).astype(np.float64)

    # 96 slot-of-day one-hot indicators (captures exact 15-min intraday shape)
    slot_oh = np.zeros((n, SLOTS_PER_DAY), dtype=np.float64)
    slot_oh[np.arange(n), slot] = 1.0

    # Weekend x 24 hourly blocks (allows weekend shape to differ cleanly from weekday)
    hour_blk = slot // 4
    wknd_hr_oh = np.zeros((n, 24), dtype=np.float64)
    wknd_hr_oh[np.arange(n), hour_blk] = is_wknd

    # Day-of-week one-hot (Mon..Sat, Sun absorbed by intercept/base)
    dow_oh = np.zeros((n, 6), dtype=np.float64)
    for d in range(6):
        dow_oh[:, d] = (dow == d).astype(np.float64)

    # Annual seasonal Fourier terms
    yr_angle = 2.0 * np.pi * doy / 365.0
    annual_feats = np.column_stack([
        np.sin(yr_angle),
        np.cos(yr_angle),
        np.sin(2.0 * yr_angle),
        np.cos(2.0 * yr_angle),
    ])

    # Temperature & cooling/heating degree features
    t_vals = temp_c
    cdd = np.maximum(0.0, t_vals - 26.0)
    hdd = np.maximum(0.0, 18.0 - t_vals)
    temp_feats = np.column_stack([t_vals / 30.0, cdd / 10.0, hdd / 10.0])

    # Trend + autoregressive lag features
    trend = (indices.astype(np.float64) / max(total_len, 1))
    lag_feats = np.column_stack([
        np.ones(n, dtype=np.float64),
        trend,
        lag_1d,
        lag_2d,
        lag_7d,
        prev_day_mean,
    ])

    return np.hstack([lag_feats, slot_oh, wknd_hr_oh, dow_oh, annual_feats, temp_feats])


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 12.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit standardized Ridge regression using closed-form normal equations."""
    # Standardize all columns except bias column 0
    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0)
    means[0] = 0.0
    stds[0] = 1.0
    stds[stds < 1e-8] = 1.0

    Xs = (X - means) / stds
    n_feat = Xs.shape[1]
    reg = np.eye(n_feat, dtype=np.float64) * alpha
    reg[0, 0] = 0.0  # do not regularize intercept

    xtx = Xs.T @ Xs + reg
    xty = Xs.T @ y
    weights = np.linalg.solve(xtx, xty)
    return weights, means, stds


def _predict_ridge(X: np.ndarray, weights: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    Xs = (X - means) / stds
    return Xs @ weights


def _extract_causal_lags(series: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract lag_1d (t-96), lag_2d (t-192), lag_7d (t-672), and prev_day_mean (t-192..t-96)."""
    lag_1d = series[indices - SLOTS_PER_DAY]
    lag_2d = series[indices - 2 * SLOTS_PER_DAY]
    lag_7d = series[indices - SLOTS_PER_WEEK]
    cs = np.concatenate(([0.0], np.cumsum(series, dtype=np.float64)))
    prev_day_mean = (cs[indices - SLOTS_PER_DAY] - cs[indices - 2 * SLOTS_PER_DAY]) / float(SLOTS_PER_DAY)
    return lag_1d, lag_2d, lag_7d, prev_day_mean


def _roll_forward_forecast(
    history_kw: np.ndarray,
    history_dts: list[datetime],
    history_temp: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    horizon_days: int,
    total_len_ref: int,
) -> np.ndarray:
    """Forecast `horizon_days` ahead (96 * horizon_days slots) day-by-day strictly causally."""
    n_hist = len(history_kw)
    buf = np.concatenate([history_kw, np.zeros(horizon_days * SLOTS_PER_DAY, dtype=np.float64)])

    # Extrapolate diurnal + seasonal temperature proxy cleanly into the forecast horizon
    future_temp = np.zeros(horizon_days * SLOTS_PER_DAY, dtype=np.float64)
    last_dt = history_dts[-1]
    recent_mean_temp = float(np.mean(history_temp[-SLOTS_PER_DAY * 3 :]))
    future_dts: list[datetime] = []
    for step in range(1, horizon_days * SLOTS_PER_DAY + 1):
        dt = last_dt + timedelta(minutes=15 * step)
        future_dts.append(dt)
        slot_s = (dt.hour * 60 + dt.minute) // 15
        doy = dt.timetuple().tm_yday
        future_temp[step - 1] = recent_mean_temp + 5.5 * np.sin(2.0 * np.pi * (slot_s - 36) / SLOTS_PER_DAY) + 0.05 * np.cos(
            2.0 * np.pi * (doy - 150) / 365.0
        )

    preds = np.zeros(horizon_days * SLOTS_PER_DAY, dtype=np.float64)
    for d in range(horizon_days):
        start = n_hist + d * SLOTS_PER_DAY
        end = start + SLOTS_PER_DAY
        idx_arr = np.arange(start, end, dtype=np.int32)
        sl = slice(d * SLOTS_PER_DAY, (d + 1) * SLOTS_PER_DAY)

        lag_1d, lag_2d, lag_7d, prev_day_mean = _extract_causal_lags(buf, idx_arr)
        X_day = _build_design_matrix(
            idx_arr,
            future_dts[sl],
            future_temp[sl],
            lag_1d,
            lag_2d,
            lag_7d,
            prev_day_mean,
            total_len_ref,
        )
        y_day = np.maximum(10.0, _predict_ridge(X_day, weights, means, stds))
        buf[start:end] = y_day
        preds[sl] = y_day

    return np.round(preds, 2)


def _compute_metrics(actual: np.ndarray, pred: np.ndarray, valid_mask: np.ndarray) -> dict[str, float]:
    """Compute WAPE, MAPE, RMSE, and MAE on valid (non-masked) slots."""
    if not np.any(valid_mask):
        return {"wape_pct": 0.0, "mape_pct": 0.0, "rmse_kw": 0.0, "mae_kw": 0.0}
    a = actual[valid_mask]
    p = pred[valid_mask]
    abs_err = np.abs(a - p)
    wape = float(np.sum(abs_err) / max(np.sum(np.abs(a)), 1.0) * 100.0)
    mape = float(np.mean(abs_err / np.maximum(a, 50.0)) * 100.0)
    rmse = float(np.sqrt(np.mean((a - p) ** 2)))
    mae = float(np.mean(abs_err))
    return {
        "wape_pct": round(wape, 2),
        "mape_pct": round(mape, 2),
        "rmse_kw": round(rmse, 1),
        "mae_kw": round(mae, 1),
    }


def _roll_forward_gbrt(
    gbrt: FastGBRT15m,
    history_kw: np.ndarray,
    history_dts: list[datetime],
    history_temp: np.ndarray,
    horizon_days: int,
) -> np.ndarray:
    """Roll FastGBRT15m forward `horizon_days` (96*horizon_days slots) strictly causally."""
    n_hist = len(history_kw)
    buf = np.concatenate([history_kw, np.zeros(horizon_days * SLOTS_PER_DAY, dtype=np.float64)])

    future_temp = np.zeros(horizon_days * SLOTS_PER_DAY, dtype=np.float64)
    last_dt = history_dts[-1]
    recent_mean_temp = float(np.mean(history_temp[-SLOTS_PER_DAY * 3 :]))
    future_dts: list[datetime] = []
    for step in range(1, horizon_days * SLOTS_PER_DAY + 1):
        dt = last_dt + timedelta(minutes=15 * step)
        future_dts.append(dt)
        slot_s = (dt.hour * 60 + dt.minute) // 15
        doy = dt.timetuple().tm_yday
        future_temp[step - 1] = recent_mean_temp + 5.5 * np.sin(2.0 * np.pi * (slot_s - 36) / SLOTS_PER_DAY) + 0.05 * np.cos(
            2.0 * np.pi * (doy - 150) / 365.0
        )

    preds = np.zeros(horizon_days * SLOTS_PER_DAY, dtype=np.float64)
    for d in range(horizon_days):
        start = n_hist + d * SLOTS_PER_DAY
        end = start + SLOTS_PER_DAY
        idx_arr = np.arange(start, end, dtype=np.int32)
        sl = slice(d * SLOTS_PER_DAY, (d + 1) * SLOTS_PER_DAY)
        X_day = FastGBRT15m.build_features(idx_arr, future_dts[sl], future_temp[sl], buf)
        y_day = gbrt.predict(X_day)
        buf[start:end] = y_day
        preds[sl] = y_day
    return np.round(preds, 2)


def train_and_forecast_feeder(
    feeder_raw: dict[str, Any],
    timestamps: list[str],
    ambient_temp_c: np.ndarray,
    forecast_horizon_days: int = 7,
    ridge_alpha: float = 14.0,
    precomputed_imp: dict[str, Any] | None = None,
    cnn_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run imputation -> profiling -> Ridge + GBRT + PyTorch 1D-CNN + Ensemble -> 7-day forecast."""
    ridge_alpha = float(np.clip(ridge_alpha, 0.5, 500.0))
    imp = precomputed_imp if precomputed_imp is not None else detect_and_impute_masked(
        feeder_raw["masked_kw"],
        timestamps,
        true_kw=feeder_raw.get("true_kw"),
    )
    imputed_kw = imp["imputed_kw"]
    dts = imp["dts"]
    dow = imp["dow"]
    slot_of_day = imp["slot_of_day"]
    combined_mask = imp["combined_mask"]
    n_total = len(imputed_kw)

    profile = infer_feeder_profile(imputed_kw, dow, slot_of_day, feeder_raw["rated_kw"])

    # Determine backtest split: up to 14 held-out days at the tail, keeping at least 7 days for training
    n_days_total = n_total // SLOTS_PER_DAY
    backtest_days = min(14, max(3, n_days_total // 5))
    backtest_slots = backtest_days * SLOTS_PER_DAY
    train_end = n_total - backtest_slots

    warmup = SLOTS_PER_WEEK  # 672 slots needed for lag_7d
    train_indices = np.arange(warmup, train_end, dtype=np.int32)
    lag1_tr, lag2_tr, lag7_tr, pdm_tr = _extract_causal_lags(imputed_kw, train_indices)
    X_train = _build_design_matrix(
        train_indices,
        [dts[i] for i in train_indices],
        ambient_temp_c[train_indices],
        lag1_tr,
        lag2_tr,
        lag7_tr,
        pdm_tr,
        n_total,
    )
    y_train = imputed_kw[train_indices]
    weights_bt, means_bt, stds_bt = _fit_ridge(X_train, y_train, alpha=ridge_alpha)

    # Walk-forward 1-day-ahead (96-slot) backtest across each of the `backtest_days`
    bt_preds = np.zeros(backtest_slots, dtype=np.float64)
    bt_naive = np.zeros(backtest_slots, dtype=np.float64)
    X_bt_all_list: list[np.ndarray] = []
    for d in range(backtest_days):
        day_start = train_end + d * SLOTS_PER_DAY
        day_end = day_start + SLOTS_PER_DAY
        idx_day = np.arange(day_start, day_end, dtype=np.int32)
        l1, l2, l7, pdm = _extract_causal_lags(imputed_kw, idx_day)
        X_bt = _build_design_matrix(
            idx_day,
            [dts[i] for i in idx_day],
            ambient_temp_c[idx_day],
            l1,
            l2,
            l7,
            pdm,
            n_total,
        )
        X_bt_all_list.append(X_bt)
        bt_preds[d * SLOTS_PER_DAY : (d + 1) * SLOTS_PER_DAY] = np.maximum(
            10.0, _predict_ridge(X_bt, weights_bt, means_bt, stds_bt)
        )
        bt_naive[d * SLOTS_PER_DAY : (d + 1) * SLOTS_PER_DAY] = imputed_kw[idx_day - SLOTS_PER_WEEK]

    X_bt_all = np.vstack(X_bt_all_list)
    bt_actual = imputed_kw[train_end:n_total]
    bt_valid = ~combined_mask[train_end:n_total]
    # Fallback if a backtest window happens to be 100% masked
    eval_mask = bt_valid if np.any(bt_valid) else np.ones(backtest_slots, dtype=bool)

    model_metrics = _compute_metrics(bt_actual, bt_preds, eval_mask)
    naive_metrics = _compute_metrics(bt_actual, bt_naive, eval_mask)

    # Fit Gradient Boosted Decision Trees (FastGBRT15m) on training window & evaluate on backtest
    gbrt_bt = FastGBRT15m(n_estimators=18, learning_rate=0.16, max_depth=3)
    X_gbrt_tr = FastGBRT15m.build_features(train_indices, [dts[i] for i in train_indices], ambient_temp_c[train_indices], imputed_kw)
    gbrt_bt.fit(X_gbrt_tr, y_train)

    bt_idx_all = np.arange(train_end, n_total, dtype=np.int32)
    X_gbrt_bt = FastGBRT15m.build_features(bt_idx_all, [dts[i] for i in bt_idx_all], ambient_temp_c[bt_idx_all], imputed_kw)
    bt_gbrt = gbrt_bt.predict(X_gbrt_bt)
    gbrt_metrics = _compute_metrics(bt_actual, bt_gbrt, eval_mask)

    # PyTorch Dilated 1D-CNN metrics & Stacked Ensemble
    if cnn_out is not None:
        bt_cnn = np.asarray(cnn_out["bt_p50_kw"], dtype=np.float64)
        bt_cnn_p10 = np.asarray(cnn_out["bt_p10_kw"], dtype=np.float64)
        bt_cnn_p90 = np.asarray(cnn_out["bt_p90_kw"], dtype=np.float64)
        cnn_metrics = _compute_metrics(bt_actual, bt_cnn, eval_mask)
        in_band = (bt_actual[eval_mask] >= bt_cnn_p10[eval_mask]) & (bt_actual[eval_mask] <= bt_cnn_p90[eval_mask])
        cnn_coverage_pct = round(float(np.mean(in_band) * 100.0), 1)
    else:
        bt_cnn = bt_preds.copy()
        cnn_metrics = dict(model_metrics)
        cnn_coverage_pct = 80.0

    # Inverse-WAPE^2 stacked ensemble weights
    raw_w = {
        "ridge": 1.0 / (max(0.4, model_metrics["wape_pct"]) ** 2),
        "gbrt": 1.0 / (max(0.4, gbrt_metrics["wape_pct"]) ** 2),
        "cnn": (1.0 / (max(0.4, cnn_metrics["wape_pct"]) ** 2)) if cnn_out is not None else 0.0,
    }
    w_sum = sum(raw_w.values())
    ens_weights = {k: round(v / w_sum, 3) for k, v in raw_w.items()}
    bt_ens = ens_weights["ridge"] * bt_preds + ens_weights["gbrt"] * bt_gbrt + ens_weights["cnn"] * bt_cnn
    ens_metrics = _compute_metrics(bt_actual, bt_ens, eval_mask)

    # Per-slot (1..96) residual diagnostics on held-out backtest window (anchored on Stacked Ensemble)
    bt_slots = slot_of_day[train_end:n_total]
    residuals = bt_actual - bt_ens
    slot_mae_kw = np.zeros(SLOTS_PER_DAY, dtype=np.float64)
    slot_bias_kw = np.zeros(SLOTS_PER_DAY, dtype=np.float64)
    slot_rmse_kw = np.zeros(SLOTS_PER_DAY, dtype=np.float64)
    global_abs = np.abs(residuals[eval_mask])
    fallback_mae = float(np.mean(global_abs)) if len(global_abs) > 0 else 0.0
    for s in range(SLOTS_PER_DAY):
        sm = eval_mask & (bt_slots == s)
        if np.any(sm):
            r_s = residuals[sm]
            slot_mae_kw[s] = round(float(np.mean(np.abs(r_s))), 1)
            slot_bias_kw[s] = round(float(np.mean(r_s)), 1)
            slot_rmse_kw[s] = round(float(np.sqrt(np.mean(r_s ** 2))), 1)
        else:
            slot_mae_kw[s] = round(fallback_mae, 1)

    worst_order = np.argsort(-slot_mae_kw)[:5]
    worst_slots = [
        {
            "slot": int(s) + 1,
            "time": f"{(int(s) * 15) // 60:02d}:{(int(s) * 15) % 60:02d}",
            "mae_kw": float(slot_mae_kw[s]),
            "bias_kw": float(slot_bias_kw[s]),
        }
        for s in worst_order
    ]

    valid_res = residuals[eval_mask]
    hist_counts, hist_edges = np.histogram(valid_res, bins=12)
    residual_histogram = [
        {
            "bin_start": round(float(hist_edges[i]), 1),
            "bin_end": round(float(hist_edges[i + 1]), 1),
            "count": int(hist_counts[i]),
        }
        for i in range(len(hist_counts))
    ]

    # Alpha regularization sensitivity sweep using precomputed X_train / X_bt_all
    alpha_candidates = sorted({1.0, 5.0, 14.0, 40.0, 120.0, round(ridge_alpha, 2)})
    alpha_sweep: list[dict[str, float]] = []
    for cand_a in alpha_candidates:
        if abs(cand_a - ridge_alpha) < 1e-6:
            w_m = model_metrics
        else:
            w_c, m_c, s_c = _fit_ridge(X_train, y_train, alpha=cand_a)
            p_c = np.maximum(10.0, _predict_ridge(X_bt_all, w_c, m_c, s_c))
            w_m = _compute_metrics(bt_actual, p_c, eval_mask)
        alpha_sweep.append({
            "alpha": float(cand_a),
            "wape_pct": w_m["wape_pct"],
            "rmse_kw": w_m["rmse_kw"],
        })
    q10_hr = np.zeros(24, dtype=np.float64)
    q50_hr = np.zeros(24, dtype=np.float64)
    q75_hr = np.zeros(24, dtype=np.float64)
    q90_hr = np.zeros(24, dtype=np.float64)
    global_res = residuals[eval_mask]
    for hr in range(24):
        hr_mask = eval_mask & ((bt_slots // 4) == hr)
        r_slice = residuals[hr_mask] if np.sum(hr_mask) >= 6 else global_res
        q10_hr[hr] = float(np.quantile(r_slice, 0.10))
        q50_hr[hr] = float(np.quantile(r_slice, 0.50))
        q75_hr[hr] = float(np.quantile(r_slice, 0.75))
        q90_hr[hr] = float(np.quantile(r_slice, 0.90))

    # Refit final model on ALL available history up to n_total for future 7-day forecast
    full_indices = np.arange(warmup, n_total, dtype=np.int32)
    l1_f, l2_f, l7_f, pdm_f = _extract_causal_lags(imputed_kw, full_indices)
    X_full = _build_design_matrix(
        full_indices,
        [dts[i] for i in full_indices],
        ambient_temp_c[full_indices],
        l1_f,
        l2_f,
        l7_f,
        pdm_f,
        n_total,
    )
    weights_full, means_full, stds_full = _fit_ridge(X_full, imputed_kw[full_indices], alpha=ridge_alpha)

    future_ridge_raw = _roll_forward_forecast(
        imputed_kw,
        dts,
        ambient_temp_c,
        weights_full,
        means_full,
        stds_full,
        forecast_horizon_days,
        n_total,
    )

    gbrt_full = FastGBRT15m(n_estimators=18, learning_rate=0.16, max_depth=3)
    X_gbrt_full = FastGBRT15m.build_features(full_indices, [dts[i] for i in full_indices], ambient_temp_c[full_indices], imputed_kw)
    gbrt_full.fit(X_gbrt_full, imputed_kw[full_indices])
    future_gbrt_raw = _roll_forward_gbrt(gbrt_full, imputed_kw, dts, ambient_temp_c, forecast_horizon_days)

    if cnn_out is not None:
        future_cnn_p10 = np.asarray(cnn_out["fut_p10_kw"], dtype=np.float64)
        future_cnn_p50 = np.asarray(cnn_out["fut_p50_kw"], dtype=np.float64)
        future_cnn_p90 = np.asarray(cnn_out["fut_p90_kw"], dtype=np.float64)
    else:
        future_cnn_p10 = future_ridge_raw * 0.94
        future_cnn_p50 = future_ridge_raw.copy()
        future_cnn_p90 = future_ridge_raw * 1.06

    future_p50_raw = (
        ens_weights["ridge"] * future_ridge_raw
        + ens_weights["gbrt"] * future_gbrt_raw
        + ens_weights["cnn"] * future_cnn_p50
    )

    last_dt = dts[-1]
    future_timestamps: list[str] = []
    future_slots = np.zeros(forecast_horizon_days * SLOTS_PER_DAY, dtype=np.int32)
    for step in range(1, forecast_horizon_days * SLOTS_PER_DAY + 1):
        dt = last_dt + timedelta(minutes=15 * step)
        future_timestamps.append(dt.strftime("%Y-%m-%dT%H:%M"))
        future_slots[step - 1] = (dt.hour * 60 + dt.minute) // 15

    # Expand multi-day uncertainty slightly (sqrt(day)) beyond day 1, ensuring non-crossing P10 < P50 < P75 < P90
    day_step = (np.arange(len(future_p50_raw)) // SLOTS_PER_DAY) + 1
    horizon_scale = np.sqrt(day_step)
    hr_idx = future_slots // 4

    p50 = np.maximum(10.0, future_p50_raw + q50_hr[hr_idx] * 0.5)
    lower_spread = np.maximum(15.0, (q50_hr[hr_idx] - q10_hr[hr_idx]) * horizon_scale)
    upper75_spread = np.maximum(10.0, (q75_hr[hr_idx] - q50_hr[hr_idx]) * horizon_scale)
    upper90_spread = np.maximum(upper75_spread + 5.0, (q90_hr[hr_idx] - q50_hr[hr_idx]) * horizon_scale)

    p10 = np.maximum(10.0, p50 - lower_spread)
    p75 = p50 + upper75_spread
    p90 = p50 + upper90_spread

    # Also build backtest P10/P90 for visual chart on held-out window
    bt_hr = bt_slots // 4
    bt_p10 = np.maximum(10.0, bt_ens - np.maximum(15.0, q50_hr[bt_hr] - q10_hr[bt_hr]))
    bt_p90 = np.maximum(bt_ens, bt_ens + np.maximum(15.0, q90_hr[bt_hr] - q50_hr[bt_hr]))

    # Compute 7x96 weekday-slot heatmap matrix (Mon..Sun x 96 slots)
    heatmap_7x96 = np.zeros((7, SLOTS_PER_DAY), dtype=np.float64)
    for d in range(7):
        for s in range(SLOTS_PER_DAY):
            heatmap_7x96[d, s] = round(float(np.mean(imputed_kw[(dow == d) & (slot_of_day == s)])), 1)

    # Build compact yearly daily summary (daily mean, peak, masked_slots) for 365-day overview
    daily_summary: list[dict[str, Any]] = []
    for d_i in range(n_days_total):
        sl = slice(d_i * SLOTS_PER_DAY, (d_i + 1) * SLOTS_PER_DAY)
        daily_summary.append({
            "date": timestamps[d_i * SLOTS_PER_DAY][:10],
            "mean_kw": round(float(np.mean(imputed_kw[sl])), 1),
            "peak_kw": round(float(np.max(imputed_kw[sl])), 1),
            "masked_slots": int(np.sum(combined_mask[sl])),
        })

    return {
        "feeder_id": feeder_raw["feeder_id"],
        "substation_zone": feeder_raw["substation_zone"],
        "rated_kva": feeder_raw["rated_kva"],
        "power_factor": feeder_raw["power_factor"],
        "rated_kw": feeder_raw["rated_kw"],
        "profile": profile,
        "masking_stats": {
            "total_slots": n_total,
            "masked_slots": imp["masked_count"],
            "nan_slots": imp["nan_count"],
            "freeze_slots": imp["freeze_count"],
            "masked_pct": imp["masked_pct"],
            "imputation_mape": imp["imputation_metrics"]["imputation_mape"],
            "imputation_rmse_kw": imp["imputation_metrics"]["imputation_rmse_kw"],
        },
        "metrics": {
            "ridge": model_metrics,
            "gbrt": gbrt_metrics,
            "cnn": cnn_metrics,
            "ensemble": ens_metrics,
            "naive": naive_metrics,
            "ridge_alpha": round(ridge_alpha, 2),
            "wape_improvement_pct": round(naive_metrics["wape_pct"] - ens_metrics["wape_pct"], 2),
        },
        "ml_artifacts": {
            "ensemble_weights": ens_weights,
            "gbrt_feature_importances": gbrt_full.feature_importances,
            "cnn_coverage_pct": cnn_coverage_pct,
            "cnn_activations": cnn_out["conv_activations"] if cnn_out is not None else [],
            "day1_input_norm": cnn_out["day1_input_norm"] if cnn_out is not None else [],
            "embedding_2d": cnn_out["embedding_2d"] if cnn_out is not None else [0.0, 0.0],
        },
        "diagnostics": {
            "slot_mae_kw": slot_mae_kw.tolist(),
            "slot_bias_kw": slot_bias_kw.tolist(),
            "slot_rmse_kw": slot_rmse_kw.tolist(),
            "worst_slots": worst_slots,
            "residual_histogram": residual_histogram,
            "alpha_sweep": alpha_sweep,
        },
        "backtest": {
            "days": backtest_days,
            "timestamps": timestamps[train_end:n_total],
            "raw_masked_kw": [None if np.isnan(v) else round(float(v), 2) for v in feeder_raw["masked_kw"][train_end:n_total]],
            "imputed_kw": [round(float(v), 2) for v in bt_actual],
            "predicted_kw": [round(float(v), 2) for v in bt_ens],
            "ridge_kw": [round(float(v), 2) for v in bt_preds],
            "gbrt_kw": [round(float(v), 2) for v in bt_gbrt],
            "cnn_kw": [round(float(v), 2) for v in bt_cnn],
            "naive_kw": [round(float(v), 2) for v in bt_naive],
            "p10_kw": [round(float(v), 2) for v in bt_p10],
            "p90_kw": [round(float(v), 2) for v in bt_p90],
            "is_masked": [bool(v) for v in combined_mask[train_end:n_total]],
        },
        "forecast": {
            "horizon_days": forecast_horizon_days,
            "timestamps": future_timestamps,
            "slot_of_day": [int(s) for s in future_slots],
            "p10_kw": [round(float(v), 2) for v in p10],
            "p50_kw": [round(float(v), 2) for v in p50],
            "p75_kw": [round(float(v), 2) for v in p75],
            "p90_kw": [round(float(v), 2) for v in p90],
            "ridge_p50_kw": [round(float(v), 2) for v in future_ridge_raw],
            "gbrt_p50_kw": [round(float(v), 2) for v in future_gbrt_raw],
            "cnn_p50_kw": [round(float(v), 2) for v in future_cnn_p50],
            "cnn_p10_kw": [round(float(v), 2) for v in future_cnn_p10],
            "cnn_p90_kw": [round(float(v), 2) for v in future_cnn_p90],
        },
        "heatmap_7x96": heatmap_7x96.tolist(),
        "daily_summary": daily_summary,
        # Keep raw arrays for deep inspection of any historical day
        "_raw_masked_kw": feeder_raw["masked_kw"],
        "_imputed_kw": imputed_kw,
        "_combined_mask": combined_mask,
        "_true_kw": feeder_raw.get("true_kw"),
        "_precomputed_imp": imp,
        "_cnn_out": cnn_out,
    }


def train_full_fleet_models(
    ds: dict[str, Any],
    cnn_hidden_channels: int = 16,
    cnn_epochs: int = 12,
    cnn_lr: float = 0.012,
    existing_results: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run imputation -> GlobalFeederTCN (PyTorch 1D-CNN) -> per-feeder GBRT + Ridge + Ensemble."""
    timestamps = ds["timestamps"]
    temp_c = ds["ambient_temp_c"]
    n_days_total = len(timestamps) // SLOTS_PER_DAY
    backtest_days = min(14, max(3, n_days_total // 5))

    imp_map: dict[str, dict[str, Any]] = {}
    cnn_items: list[dict[str, Any]] = []
    for fid, f_raw in ds["feeders"].items():
        if existing_results and fid in existing_results and existing_results[fid].get("_precomputed_imp") is not None:
            imp = existing_results[fid]["_precomputed_imp"]
        else:
            imp = detect_and_impute_masked(f_raw["masked_kw"], timestamps, true_kw=f_raw.get("true_kw"))
        imp_map[fid] = imp
        cnn_items.append({"feeder_id": fid, **imp})

    cnn_bundle = train_global_cnn_fleet(
        cnn_items,
        timestamps=timestamps,
        ambient_temp_c=temp_c,
        backtest_days=backtest_days,
        hidden_channels=int(np.clip(cnn_hidden_channels, 8, 40)),
        epochs=int(np.clip(cnn_epochs, 4, 30)),
        lr=float(np.clip(cnn_lr, 0.001, 0.03)),
    )

    feeder_results: dict[str, dict[str, Any]] = {}
    embeddings: list[dict[str, Any]] = []
    for fid, f_raw in ds["feeders"].items():
        cnn_out = cnn_bundle["feeders"].get(fid)
        res = train_and_forecast_feeder(
            f_raw,
            timestamps=timestamps,
            ambient_temp_c=temp_c,
            forecast_horizon_days=7,
            precomputed_imp=imp_map[fid],
            cnn_out=cnn_out,
        )
        feeder_results[fid] = res
        embeddings.append({
            "feeder_id": fid,
            "archetype": res["profile"]["inferred_archetype"],
            "x": res["ml_artifacts"]["embedding_2d"][0],
            "y": res["ml_artifacts"]["embedding_2d"][1],
            "cnn_wape": res["metrics"]["cnn"]["wape_pct"],
            "ensemble_wape": res["metrics"]["ensemble"]["wape_pct"],
        })

    return {
        "feeder_results": feeder_results,
        "cnn_summary": {
            "architecture": cnn_bundle["architecture"],
            "loss_history": cnn_bundle["loss_history"],
            "embeddings": embeddings,
        },
    }
