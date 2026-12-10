"""Industry-grade PyTorch Dilated 1D-CNN (GlobalFeederTCN) & Vectorized Gradient Boosted Trees.

Implements:
1. GlobalFeederTCN: Multi-feeder sequence-to-sequence dilated 1D-CNN with learned feeder
   embeddings, Squeeze-and-Excitation channel attention, masking-awareness channels, and
   non-crossing Pinball Quantile heads (P10 / P50 / P90).
2. FastGBRT15m: Vectorized depth-3 Gradient Boosted Regression Trees in pure NumPy with
   exact split-gain feature importance.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))

SLOTS_PER_DAY = 96


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation channel attention for 1D temporal feature maps."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(4, channels // reduction)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, L]
        s = x.mean(dim=-1)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(s)))).unsqueeze(-1)
        return x * w


class DilatedResBlock1D(nn.Module):
    """Residual dilated 1D-Conv block with GroupNorm, GELU, and SE attention."""

    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.06) -> None:
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        groups = 4 if channels % 4 == 0 else 1
        self.conv = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.norm = nn.GroupNorm(groups, channels)
        self.drop = nn.Dropout(dropout)
        self.se = SEBlock1D(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm(self.conv(x)))
        h = self.drop(h)
        h = self.se(h)
        return F.gelu(x + h)


class GlobalFeederTCN(nn.Module):
    """Multi-feeder Dilated 1D-CNN predicting non-crossing 96-slot P10/P50/P90 forecasts."""

    def __init__(
        self,
        num_feeders: int,
        in_channels: int = 8,
        emb_dim: int = 12,
        hidden_channels: int = 16,
        num_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.feeder_emb = nn.Embedding(max(1, num_feeders), emb_dim)
        self.stem = nn.Conv1d(in_channels + emb_dim, hidden_channels, kernel_size=3, padding=1)
        dilations = [2**i for i in range(num_blocks)]
        self.blocks = nn.ModuleList(
            [DilatedResBlock1D(hidden_channels, kernel_size=5, dilation=d) for d in dilations]
        )
        self.head = nn.Conv1d(hidden_channels, 3, kernel_size=1)

    def forward(self, x: torch.Tensor, feeder_idx: torch.Tensor, return_features: bool = False) -> tuple[torch.Tensor, ...]:
        # x: [B, 8, 96], feeder_idx: [B]
        emb = self.feeder_emb(feeder_idx).unsqueeze(-1).expand(-1, -1, x.shape[-1])
        h = F.gelu(self.stem(torch.cat([x, emb], dim=1)))
        for blk in self.blocks:
            h = blk(h)
        raw = self.head(h)  # [B, 3, 96] -> (lower_delta_raw, p50, upper_delta_raw)
        p50 = raw[:, 1, :]
        p10 = p50 - F.softplus(raw[:, 0, :]) - 0.02
        p90 = p50 + F.softplus(raw[:, 2, :]) + 0.02
        out = torch.stack([p10, p50, p90], dim=1)
        if return_features:
            return out, h
        return (out,)


def _pinball_quantile_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Joint pinball loss for (P10, P50, P90) plus Huber anchor on P50."""
    quantiles = (0.10, 0.50, 0.90)
    loss = F.smooth_l1_loss(pred[:, 1, :], target, beta=0.15) * 0.5
    for qi, q in enumerate(quantiles):
        err = target - pred[:, qi, :]
        loss = loss + torch.mean(torch.maximum(q * err, (q - 1.0) * err))
    return loss


def _build_daily_cnn_tensor_for_day(
    day_i: int,
    series_norm: np.ndarray,
    mask_arr: np.ndarray,
    temp_norm: np.ndarray,
    dts: list[datetime],
    slot_sin: np.ndarray,
    slot_cos: np.ndarray,
    override_prev_day_norm: np.ndarray | None = None,
) -> np.ndarray:
    """Build [8, 96] input tensor for target day index `day_i` (>= 7)."""
    sl_t = slice(day_i * SLOTS_PER_DAY, (day_i + 1) * SLOTS_PER_DAY)
    sl_1 = slice((day_i - 1) * SLOTS_PER_DAY, day_i * SLOTS_PER_DAY)
    sl_7 = slice((day_i - 7) * SLOTS_PER_DAY, (day_i - 6) * SLOTS_PER_DAY)

    y_1 = override_prev_day_norm if override_prev_day_norm is not None else series_norm[sl_1]
    y_7 = series_norm[sl_7]
    m_1 = np.zeros(SLOTS_PER_DAY, dtype=np.float32) if override_prev_day_norm is not None else mask_arr[sl_1]
    m_7 = mask_arr[sl_7]

    if sl_t.stop <= len(dts):
        is_wknd = 1.0 if dts[day_i * SLOTS_PER_DAY].weekday() >= 5 else 0.0
        t_slice = temp_norm[sl_t]
    else:
        # Horizon extrapolation uses inferred weekday & recent diurnal temp
        last_dt = dts[-1]
        days_ahead = day_i - (len(dts) // SLOTS_PER_DAY) + 1
        target_wd = (last_dt.weekday() + days_ahead) % 7
        is_wknd = 1.0 if target_wd >= 5 else 0.0
        t_slice = temp_norm[-SLOTS_PER_DAY:]

    wknd_arr = np.full(SLOTS_PER_DAY, is_wknd, dtype=np.float32)
    return np.stack([y_1, y_7, m_1, m_7, t_slice, slot_sin, slot_cos, wknd_arr], axis=0).astype(np.float32)


def train_global_cnn_fleet(
    feeder_items: list[dict[str, Any]],
    timestamps: list[str],
    ambient_temp_c: np.ndarray,
    backtest_days: int,
    hidden_channels: int = 16,
    epochs: int = 10,
    lr: float = 0.014,
    seed: int = 42,
) -> dict[str, Any]:
    """Train GlobalFeederTCN across all feeders in one fleet pass and return per-feeder forecasts & internals."""
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    dts = [datetime.fromisoformat(ts) for ts in timestamps]
    n_days_total = len(timestamps) // SLOTS_PER_DAY
    train_days_end = n_days_total - backtest_days

    slots = np.arange(SLOTS_PER_DAY, dtype=np.float32)
    slot_sin = np.sin(2.0 * np.pi * slots / SLOTS_PER_DAY)
    slot_cos = np.cos(2.0 * np.pi * slots / SLOTS_PER_DAY)

    t_mean = float(np.mean(ambient_temp_c))
    t_std = max(1.0, float(np.std(ambient_temp_c)))
    temp_norm = ((ambient_temp_c - t_mean) / t_std).astype(np.float32)

    X_train_list: list[np.ndarray] = []
    Y_train_list: list[np.ndarray] = []
    F_train_list: list[int] = []

    X_val_list: list[np.ndarray] = []
    Y_val_list: list[np.ndarray] = []
    F_val_list: list[int] = []

    feeder_meta: list[dict[str, Any]] = []

    for f_idx, item in enumerate(feeder_items):
        imp = item["imputed_kw"].astype(np.float32)
        mask = item["combined_mask"].astype(np.float32)
        mean_kw = float(np.mean(imp[: train_days_end * SLOTS_PER_DAY]))
        std_kw = max(25.0, float(np.std(imp[: train_days_end * SLOTS_PER_DAY])))
        series_norm = (imp - mean_kw) / std_kw

        feeder_meta.append({
            "feeder_id": item["feeder_id"],
            "mean_kw": mean_kw,
            "std_kw": std_kw,
            "series_norm": series_norm,
            "mask": mask,
            "imp_kw": imp,
        })

        for d in range(7, train_days_end):
            x_d = _build_daily_cnn_tensor_for_day(d, series_norm, mask, temp_norm, dts, slot_sin, slot_cos)
            y_d = series_norm[d * SLOTS_PER_DAY : (d + 1) * SLOTS_PER_DAY]
            X_train_list.append(x_d)
            Y_train_list.append(y_d)
            F_train_list.append(f_idx)

        for d in range(train_days_end, n_days_total):
            x_d = _build_daily_cnn_tensor_for_day(d, series_norm, mask, temp_norm, dts, slot_sin, slot_cos)
            y_d = series_norm[d * SLOTS_PER_DAY : (d + 1) * SLOTS_PER_DAY]
            X_val_list.append(x_d)
            Y_val_list.append(y_d)
            F_val_list.append(f_idx)

    X_tr = torch.from_numpy(np.stack(X_train_list))
    Y_tr = torch.from_numpy(np.stack(Y_train_list))
    F_tr = torch.tensor(F_train_list, dtype=torch.long)

    X_va = torch.from_numpy(np.stack(X_val_list))
    Y_va = torch.from_numpy(np.stack(Y_val_list))
    F_va = torch.tensor(F_val_list, dtype=torch.long)

    model = GlobalFeederTCN(
        num_feeders=len(feeder_items),
        in_channels=8,
        emb_dim=12,
        hidden_channels=hidden_channels,
        num_blocks=2,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    n_tr = len(X_tr)
    batch_size = min(512, max(32, n_tr // 4))
    loss_history: list[dict[str, float]] = []

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch_perm = torch.from_numpy(np_rng.permutation(n_tr))
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, n_tr, batch_size):
            idx = torch_perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            (pred,) = model(X_tr[idx], F_tr[idx])
            loss = _pinball_quantile_loss(pred, Y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        # Log validation loss periodically (and first/last epochs)
        model.eval()
        with torch.no_grad():
            (val_pred,) = model(X_va, F_va)
            val_loss = float(_pinball_quantile_loss(val_pred, Y_va).item())
        loss_history.append({
            "epoch": ep,
            "train_loss": round(ep_loss / max(1, n_batches), 4),
            "val_loss": round(val_loss, 4),
        })

    # Extract backtest predictions, 7-day future predictions, and conv1d activation maps
    model.eval()
    per_feeder_out: dict[str, dict[str, Any]] = {}

    with torch.no_grad():
        # 2D PCA projection of learned feeder embeddings for visualization
        emb_w = model.feeder_emb.weight.detach().cpu().numpy()
        emb_centered = emb_w - np.mean(emb_w, axis=0, keepdims=True)
        if emb_centered.shape[0] >= 2:
            _, _, vt = np.linalg.svd(emb_centered, full_matrices=False)
            emb_2d = emb_centered @ vt[:2].T
        else:
            emb_2d = np.zeros((emb_centered.shape[0], 2), dtype=np.float32)

        for f_idx, meta in enumerate(feeder_meta):
            fid = meta["feeder_id"]
            mean_kw = meta["mean_kw"]
            std_kw = meta["std_kw"]
            s_norm = meta["series_norm"]
            mask = meta["mask"]

            # Backtest days (train_days_end .. n_days_total - 1)
            bt_x = np.stack([
                _build_daily_cnn_tensor_for_day(d, s_norm, mask, temp_norm, dts, slot_sin, slot_cos)
                for d in range(train_days_end, n_days_total)
            ])
            f_tensor = torch.full((len(bt_x),), f_idx, dtype=torch.long)
            (bt_q,) = model(torch.from_numpy(bt_x), f_tensor)
            bt_q_np = bt_q.numpy() * std_kw + mean_kw
            bt_p10 = np.maximum(10.0, bt_q_np[:, 0, :].reshape(-1))
            bt_p50 = np.maximum(10.0, bt_q_np[:, 1, :].reshape(-1))
            bt_p90 = np.maximum(bt_p50, bt_q_np[:, 2, :].reshape(-1))

            # Future 7-day roll-forward (day 0 uses observed d-1, day k>0 uses predicted P50 from k-1, all use observed d-7)
            fut_p10_list: list[np.ndarray] = []
            fut_p50_list: list[np.ndarray] = []
            fut_p90_list: list[np.ndarray] = []
            day1_activations: np.ndarray | None = None
            day1_input: np.ndarray | None = None

            # Extend s_norm with predicted days for clean d-1 & d-7 lookup
            ext_norm = s_norm.copy()
            ext_mask = mask.copy()
            prev_override: np.ndarray | None = None

            for h_day in range(7):
                target_day_i = n_days_total + h_day
                # For h_day > 0, d-7 is still in historical ext_norm if target_day_i - 7 < n_days_total!
                # Append placeholder day to ext_norm as we go
                x_h = _build_daily_cnn_tensor_for_day(
                    target_day_i,
                    ext_norm,
                    ext_mask,
                    temp_norm,
                    dts,
                    slot_sin,
                    slot_cos,
                    override_prev_day_norm=prev_override,
                )
                x_t = torch.from_numpy(x_h).unsqueeze(0)
                f_t = torch.tensor([f_idx], dtype=torch.long)
                q_out, feat_map = model(x_t, f_t, return_features=True)
                q_np = q_out[0].numpy()

                if h_day == 0:
                    day1_activations = feat_map[0, :12, :].numpy()  # top 12 Conv1D filter channels x 96 slots
                    day1_input = x_h

                prev_override = q_np[1, :].astype(np.float32)
                ext_norm = np.concatenate([ext_norm, prev_override])
                ext_mask = np.concatenate([ext_mask, np.zeros(SLOTS_PER_DAY, dtype=np.float32)])

                p10_d = np.maximum(10.0, q_np[0, :] * std_kw + mean_kw)
                p50_d = np.maximum(p10_d, q_np[1, :] * std_kw + mean_kw)
                p90_d = np.maximum(p50_d, q_np[2, :] * std_kw + mean_kw)
                fut_p10_list.append(p10_d)
                fut_p50_list.append(p50_d)
                fut_p90_list.append(p90_d)

            per_feeder_out[fid] = {
                "bt_p10_kw": bt_p10,
                "bt_p50_kw": bt_p50,
                "bt_p90_kw": bt_p90,
                "fut_p10_kw": np.round(np.concatenate(fut_p10_list), 2),
                "fut_p50_kw": np.round(np.concatenate(fut_p50_list), 2),
                "fut_p90_kw": np.round(np.concatenate(fut_p90_list), 2),
                "conv_activations": np.round(day1_activations, 3).tolist() if day1_activations is not None else [],
                "day1_input_norm": np.round(day1_input[0], 3).tolist() if day1_input is not None else [],
                "embedding_2d": [round(float(emb_2d[f_idx, 0]), 3), round(float(emb_2d[f_idx, 1]), 3)],
            }

    total_params = sum(p.numel() for p in model.parameters())
    return {
        "architecture": {
            "name": "GlobalFeederTCN (Dilated 1D-CNN + SE Attention)",
            "in_channels": 8,
            "hidden_channels": hidden_channels,
            "dilations": [1, 2],
            "kernel_size": 5,
            "emb_dim": 12,
            "total_params": int(total_params),
            "epochs": epochs,
            "loss": "Joint Pinball Quantile (P10/P50/P90) + Huber",
        },
        "loss_history": loss_history,
        "feeders": per_feeder_out,
    }


# ==================== Vectorized Depth-3 Gradient Boosted Regression Trees ====================


class _TreeNode:
    __slots__ = ("feat", "thresh", "left", "right", "value")

    def __init__(
        self,
        feat: int = -1,
        thresh: float = 0.0,
        left: _TreeNode | None = None,
        right: _TreeNode | None = None,
        value: float = 0.0,
    ) -> None:
        self.feat = feat
        self.thresh = thresh
        self.left = left
        self.right = right
        self.value = value


def _fit_tree(
    X: np.ndarray,
    grad: np.ndarray,
    depth: int,
    max_depth: int,
    min_leaf: int,
    cand_thresholds: list[np.ndarray],
    gains: np.ndarray,
) -> _TreeNode:
    n = len(grad)
    if depth >= max_depth or n < min_leaf * 2:
        return _TreeNode(value=float(np.mean(grad)))

    total_sum = float(np.sum(grad))
    parent_score = (total_sum * total_sum) / n

    best_gain = 0.0
    best_feat = -1
    best_thresh = 0.0

    for f_idx, th_arr in enumerate(cand_thresholds):
        if len(th_arr) == 0:
            continue
        col = X[:, f_idx]
        # Vectorized threshold matrix comparison across all candidate thresholds at once
        masks = col[:, None] <= th_arr[None, :]  # [n, k]
        n_l = np.sum(masks, axis=0)
        n_r = n - n_l
        valid = (n_l >= min_leaf) & (n_r >= min_leaf)
        if not np.any(valid):
            continue
        sum_l = grad @ masks[:, valid]
        n_l_v = n_l[valid]
        n_r_v = n_r[valid]
        sum_r = total_sum - sum_l
        scores = (sum_l * sum_l) / n_l_v + (sum_r * sum_r) / n_r_v - parent_score
        idx_max = int(np.argmax(scores))
        if scores[idx_max] > best_gain:
            best_gain = float(scores[idx_max])
            best_feat = f_idx
            best_thresh = float(th_arr[valid][idx_max])

    if best_feat < 0 or best_gain <= 1e-6:
        return _TreeNode(value=float(np.mean(grad)))

    gains[best_feat] += best_gain
    left_mask = X[:, best_feat] <= best_thresh
    left_node = _fit_tree(X[left_mask], grad[left_mask], depth + 1, max_depth, min_leaf, cand_thresholds, gains)
    right_node = _fit_tree(X[~left_mask], grad[~left_mask], depth + 1, max_depth, min_leaf, cand_thresholds, gains)
    return _TreeNode(feat=best_feat, thresh=best_thresh, left=left_node, right=right_node)


def _predict_tree_batch(node: _TreeNode, X: np.ndarray) -> np.ndarray:
    if node.feat < 0:
        return np.full(len(X), node.value, dtype=np.float64)
    mask = X[:, node.feat] <= node.thresh
    out = np.empty(len(X), dtype=np.float64)
    if np.any(mask):
        out[mask] = _predict_tree_batch(node.left, X[mask])  # type: ignore[arg-type]
    if np.any(~mask):
        out[~mask] = _predict_tree_batch(node.right, X[~mask])  # type: ignore[arg-type]
    return out


class FastGBRT15m:
    """Vectorized Gradient Boosted Decision Tree regressor for 15-min feeder demand."""

    FEATURE_NAMES: tuple[str, ...] = (
        "Lag 7d (Same Slot)",
        "Lag 1d (Yesterday)",
        "Lag 2d",
        "Prev Day Mean",
        "Slot Sin (24h)",
        "Slot Cos (24h)",
        "Slot Sin (12h)",
        "Slot Cos (12h)",
        "Day of Week",
        "Is Weekend",
        "Ambient Temp (C)",
        "Cooling Degree (CDD)",
        "Annual Season Sin",
        "Annual Season Cos",
    )

    def __init__(self, n_estimators: int = 16, learning_rate: float = 0.16, max_depth: int = 3) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.base_pred: float = 0.0
        self.trees: list[_TreeNode] = []
        self.feature_importances: dict[str, float] = {}

    @staticmethod
    def build_features(
        indices: np.ndarray,
        dts: list[datetime],
        temp_c: np.ndarray,
        series: np.ndarray,
    ) -> np.ndarray:
        n = len(indices)
        lag_1d = series[indices - SLOTS_PER_DAY]
        lag_2d = series[indices - 2 * SLOTS_PER_DAY]
        lag_7d = series[indices - 7 * SLOTS_PER_DAY]
        cs = np.concatenate(([0.0], np.cumsum(series, dtype=np.float64)))
        pdm = (cs[indices - SLOTS_PER_DAY] - cs[indices - 2 * SLOTS_PER_DAY]) / float(SLOTS_PER_DAY)

        slot = np.array([(dts[i].hour * 60 + dts[i].minute) // 15 for i in range(n)], dtype=np.float64)
        dow = np.array([dts[i].weekday() for i in range(n)], dtype=np.float64)
        is_wknd = (dow >= 5.0).astype(np.float64)
        doy = np.array([dts[i].timetuple().tm_yday for i in range(n)], dtype=np.float64)

        ang1 = 2.0 * np.pi * slot / SLOTS_PER_DAY
        ang2 = 4.0 * np.pi * slot / SLOTS_PER_DAY
        yr_ang = 2.0 * np.pi * doy / 365.0
        cdd = np.maximum(0.0, temp_c - 26.0)

        return np.column_stack([
            lag_7d,
            lag_1d,
            lag_2d,
            pdm,
            np.sin(ang1),
            np.cos(ang1),
            np.sin(ang2),
            np.cos(ang2),
            dow,
            is_wknd,
            temp_c,
            cdd,
            np.sin(yr_ang),
            np.cos(yr_ang),
        ])

    def fit(self, X: np.ndarray, y: np.ndarray, subsample_max: int = 1800) -> None:
        # Subsample evenly across the year if > subsample_max for ultra-fast tree fitting
        if len(X) > subsample_max:
            step = max(1, len(X) // subsample_max)
            X_fit = X[::step]
            y_fit = y[::step]
        else:
            X_fit = X
            y_fit = y

        self.base_pred = float(np.mean(y_fit))
        pred = np.full(len(y_fit), self.base_pred, dtype=np.float64)

        # Precompute 10 quantile thresholds per feature
        cand_thresholds: list[np.ndarray] = []
        qs = np.linspace(0.08, 0.92, 10)
        for f in range(X_fit.shape[1]):
            vals = np.unique(np.quantile(X_fit[:, f], qs))
            cand_thresholds.append(vals)

        gains = np.zeros(X_fit.shape[1], dtype=np.float64)
        self.trees = []
        min_leaf = max(20, len(X_fit) // 80)

        for _ in range(self.n_estimators):
            residual = y_fit - pred
            tree = _fit_tree(X_fit, residual, 0, self.max_depth, min_leaf, cand_thresholds, gains)
            self.trees.append(tree)
            pred += self.learning_rate * _predict_tree_batch(tree, X_fit)

        total_gain = float(np.sum(gains))
        if total_gain > 0:
            norm_gains = (gains / total_gain) * 100.0
        else:
            norm_gains = np.zeros_like(gains)
        self.feature_importances = {
            name: round(float(val), 1) for name, val in zip(self.FEATURE_NAMES, norm_gains)
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        pred = np.full(len(X), self.base_pred, dtype=np.float64)
        for tree in self.trees:
            pred += self.learning_rate * _predict_tree_batch(tree, X)
        return np.maximum(10.0, pred)
