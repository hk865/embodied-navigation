"""两级解耦 V2 本体观测器的三阶段课程训练、温度校准与细粒度诊断评估。"""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from .dataset import stratified_terrain_split
from .v2_observer import (
    STATE_NAMES,
    build_moe_features,
    build_stage_a_detector,
    build_v2_motion_observer,
    reconstruct_projected_gravity,
)


def _load_episode_arrays(ep_dir, use_moe=True):
    """读取单条轨迹，兼容缺少重力或失败标签的早期数据集。"""
    features = np.load(ep_dir / "features.npy", mmap_mode="r", allow_pickle=False)
    vel_body = np.load(ep_dir / "vel_body.npy", mmap_mode="r", allow_pickle=False)
    zupt = np.load(ep_dir / "zupt.npy", mmap_mode="r", allow_pickle=False)
    slip = np.load(ep_dir / "slip.npy", mmap_mode="r", allow_pickle=False)
    n = len(features)

    gravity_path = ep_dir / "projected_gravity.npy"
    if gravity_path.is_file():
        proj_g = np.load(gravity_path, mmap_mode="r", allow_pickle=False)
    else:
        quat = np.load(ep_dir / "quat_wxyz.npy", mmap_mode="r", allow_pickle=False)
        proj_g = reconstruct_projected_gravity(quat)

    stalled_path = ep_dir / "stalled.npy"
    stalled = np.load(stalled_path, mmap_mode="r", allow_pickle=False) if stalled_path.is_file() else np.zeros(n, dtype="f4")
    unstable_path = ep_dir / "unstable.npy"
    unstable = np.load(unstable_path, mmap_mode="r", allow_pickle=False) if unstable_path.is_file() else np.zeros(n, dtype="f4")

    sensor = np.concatenate([features, proj_g], axis=1).astype("f4")
    states = np.column_stack([zupt, slip, stalled, unstable]).astype("f4")

    actions = np.asarray(features[:, 30:42], dtype=np.float32)
    action_diff = np.zeros((n, 1), dtype=np.float32)
    if n > 1:
        action_diff[1:, 0] = np.linalg.norm(actions[1:] - actions[:-1], axis=-1)

    latent_path = ep_dir / "policy_latent.npy"
    gates_path = ep_dir / "policy_gates.npy"
    if use_moe and latent_path.is_file() and gates_path.is_file():
        latent = np.load(latent_path, mmap_mode="r", allow_pickle=False)
        gates = np.load(gates_path, mmap_mode="r", allow_pickle=False)
        moe = build_moe_features(latent, gates)
    else:
        moe = np.zeros((n, 42), dtype=np.float32)

    return {
        "sensor": sensor,
        "moe": moe,
        "action_diff": action_diff,
        "vel_body": np.asarray(vel_body, dtype=np.float32),
        "states": states,
    }


def _safe_stratified_split(records, fraction, seed):
    """对样本分布较稀疏的迷你/合成测试集也确保零崩溃的分层划分。"""
    if len(records) < 2:
        raise ValueError("划分至少需要两条轨迹")
    return stratified_terrain_split(records, fraction, seed)


class CurriculumSequenceDataset:
    """加载多地形轨迹并切分为因果定长窗口，严格隔离 train/cal/val 的通道统计。"""

    def __init__(
        self,
        directory,
        window_size=40,
        train_stride=8,
        eval_stride=16,
        val_fraction=0.2,
        cal_fraction_in_train=0.12,
        seed=42,
        use_moe=True,
    ):
        self.root = Path(directory)
        if window_size < 8:
            raise ValueError("因果窗口长度至少需 8 帧")
        manifest = self.root / "manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()).get("status") in {"running", "failed"}:
            raise ValueError("采集尚未成功结束，不能用于训练")

        records = []
        for path in sorted(self.root.glob("*/episode.json")):
            if path.parent.name.startswith(".partial-"):
                continue
            meta = json.loads(path.read_text())
            if meta["episode_id"] != path.parent.name:
                raise ValueError("分片目录与轨迹编号不符")
            if meta["frames"] >= window_size:
                records.append(meta)
        if len(records) < 2:
            raise ValueError(f"满足窗口长度 {window_size} 的轨迹不足两条")

        self.window_size = int(window_size)
        train_pool_ids, val_ids = _safe_stratified_split(records, val_fraction, seed)
        record_map = {r["episode_id"]: r for r in records}
        train_records = [record_map[eid] for eid in train_pool_ids]
        if len(train_records) >= 4:
            train_ids, cal_ids = _safe_stratified_split(train_records, cal_fraction_in_train, seed + 1)
        else:
            train_ids, cal_ids = train_pool_ids, list(val_ids)

        self.splits = {"train": train_ids, "cal": cal_ids, "val": val_ids}
        self.episodes = {}
        for eid in set(train_ids) | set(cal_ids) | set(val_ids):
            ep_data = _load_episode_arrays(self.root / eid, use_moe=use_moe)
            ep_data["terrain"] = record_map[eid]["terrain"]
            ep_data["policy"] = record_map[eid]["policy"]
            self.episodes[eid] = ep_data

        # 统计量严格仅由训练集计算
        train_sensor = np.concatenate([self.episodes[eid]["sensor"] for eid in train_ids], axis=0)
        train_moe = np.concatenate([self.episodes[eid]["moe"] for eid in train_ids], axis=0)
        self.sensor_mean = train_sensor.mean(axis=0).astype("f4")
        self.sensor_std = np.maximum(train_sensor.std(axis=0), 1e-4).astype("f4")
        self.moe_mean = train_moe.mean(axis=0).astype("f4")
        self.moe_std = np.maximum(train_moe.std(axis=0), 1e-4).astype("f4")

        self.samples = {}
        for name, eids in self.splits.items():
            stride = int(train_stride if name == "train" else eval_stride)
            windows = []
            for eid in eids:
                length = len(self.episodes[eid]["sensor"])
                starts = list(range(0, length - window_size + 1, stride))
                if starts[-1] != length - window_size:
                    starts.append(length - window_size)
                for start in starts:
                    windows.append((eid, start))
            self.samples[name] = windows

    def iter_batches(self, split_name, batch_size, rng=None, shuffle=False):
        """按批次返回 numpy 张量切片，保持零隐式跨轨迹拼接。"""
        windows = self.samples[split_name]
        order = rng.permutation(len(windows)) if (shuffle and rng is not None) else np.arange(len(windows))
        w = self.window_size
        for pos in range(0, len(order), batch_size):
            idx_list = order[pos : pos + batch_size]
            batch_sensor, batch_moe, batch_adiff, batch_vel, batch_states, terrains = [], [], [], [], [], []
            for idx in idx_list:
                eid, start = windows[int(idx)]
                ep = self.episodes[eid]
                end = start + w
                batch_sensor.append(ep["sensor"][start:end])
                batch_moe.append(ep["moe"][start:end])
                batch_adiff.append(ep["action_diff"][start:end])
                batch_vel.append(ep["vel_body"][start:end])
                batch_states.append(ep["states"][start:end])
                terrains.append(ep["terrain"])
            yield {
                "sensor": np.stack(batch_sensor, axis=0),
                "moe": np.stack(batch_moe, axis=0),
                "action_diff": np.stack(batch_adiff, axis=0),
                "vel_body": np.stack(batch_vel, axis=0),
                "states": np.stack(batch_states, axis=0),
                "terrain": terrains,
            }

    def state_pos_weights(self, burn_in=4):
        """使用温和平方根平衡统计四类状态权重并裁剪，避免过激误报。"""
        pos = np.zeros(len(STATE_NAMES), dtype=np.float64)
        total = 0
        for eid in self.splits["train"]:
            st = self.episodes[eid]["states"][burn_in:]
            pos += st.sum(axis=0)
            total += len(st)
        neg = np.maximum(total - pos, 1.0)
        weights = np.clip(np.sqrt(neg / np.maximum(pos, 1.0)), 1.0, 5.0)
        return weights.astype("f4"), (pos / max(total, 1)).tolist()


def augment_gravity_tilt(sensor_tensor, max_deg=2.0, sensor_jitter=0.0):
    """对投影重力施加均匀随机 ±max_deg 小倾角扰动，并可选注入轻微惯导/关节速度噪声。"""
    import torch

    out = sensor_tensor.clone()
    if max_deg > 0.0:
        batch_size = sensor_tensor.shape[0]
        device = sensor_tensor.device
        axes = torch.randn((batch_size, 3), device=device)
        axes = axes / axes.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        angles = (torch.rand((batch_size, 1), device=device) * 2.0 - 1.0) * (max_deg * np.pi / 180.0)
        g = out[..., 49:52]
        cos_a = torch.cos(angles).unsqueeze(1)
        sin_a = torch.sin(angles).unsqueeze(1)
        k = axes.unsqueeze(1).expand_as(g)
        dot_kv = (k * g).sum(dim=-1, keepdim=True)
        cross_kv = torch.cross(k, g, dim=-1)
        out[..., 49:52] = g * cos_a + cross_kv * sin_a + k * dot_kv * (1.0 - cos_a)
    if sensor_jitter > 0.0:
        out[..., 0:3] += torch.randn_like(out[..., 0:3]) * (0.04 * sensor_jitter)
        out[..., 3:6] += torch.randn_like(out[..., 3:6]) * (0.008 * sensor_jitter)
        out[..., 18:30] += torch.randn_like(out[..., 18:30]) * (0.04 * sensor_jitter)
    return out


def _classification_metrics(probs, targets, thresholds=None):
    """计算四类二元状态的 Precision / Recall / F1 及宏平均 F1。"""
    if thresholds is None:
        thresholds = [0.5] * len(STATE_NAMES)
    results = {}
    f1_list = []
    for idx, name in enumerate(STATE_NAMES):
        thr = float(thresholds[idx])
        pred = probs[..., idx] >= thr
        gold = targets[..., idx] >= 0.5
        tp = float((pred & gold).sum())
        fp = float((pred & (~gold)).sum())
        fn = float(((~pred) & gold).sum())
        prec = tp / max(tp + fp, 1.0)
        rec = tp / max(tp + fn, 1.0)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-8)
        results[name] = {
            "threshold": round(thr, 3),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "pos_rate": round(float(gold.mean()), 4),
        }
        f1_list.append(f1)
    results["macro_f1"] = round(float(np.mean(f1_list)), 4)
    return results


def _tune_thresholds_on_cal(probs, targets):
    """在独立校准集逐类搜索最优分类阈值，不触碰验证集。"""
    thresholds = []
    grid = np.linspace(0.25, 0.75, 11)
    for idx in range(len(STATE_NAMES)):
        gold = targets[..., idx] >= 0.5
        best_thr, best_f1 = 0.5, -1.0
        for thr in grid:
            pred = probs[..., idx] >= thr
            tp = float((pred & gold).sum())
            fp = float((pred & (~gold)).sum())
            fn = float(((~pred) & gold).sum())
            f1 = 2.0 * tp / max(2.0 * tp + fp + fn, 1e-8)
            if f1 > best_f1:
                best_f1 = f1
                best_thr = float(thr)
        thresholds.append(best_thr)
    return thresholds


def _compute_bucket_stats(vel_err, var_vel, zupt_flags):
    """计算给定帧集合的速度精度、NEES、95% 覆盖率、标准差与相关性。"""
    if len(vel_err) == 0:
        return {"frames": 0}
    err_norm = np.linalg.norm(vel_err, axis=-1)
    pred_std = np.sqrt(np.maximum(var_vel, 1e-8))
    std_norm = np.sqrt(np.sum(np.maximum(var_vel, 1e-8), axis=-1))
    nees_per_step = np.sum((vel_err ** 2) / np.maximum(var_vel, 1e-8), axis=-1)
    cov95 = float(np.mean(nees_per_step <= 7.8147))
    rmse = float(np.sqrt(np.mean(np.sum(vel_err ** 2, axis=-1))))
    mae = float(np.mean(np.abs(vel_err)))
    rho = 0.0
    if len(err_norm) >= 10 and np.std(err_norm) > 1e-7 and np.std(std_norm) > 1e-7:
        corr = spearmanr(err_norm, std_norm).statistic
        if np.isfinite(corr):
            rho = float(corr)
    zupt_mask = zupt_flags >= 0.5
    zupt_err_norm = float(np.mean(err_norm[zupt_mask])) if np.any(zupt_mask) else None
    return {
        "frames": int(len(vel_err)),
        "vel_rmse": round(rmse, 5),
        "vel_mae": round(mae, 5),
        "nees_3d": round(float(np.mean(nees_per_step)), 4),
        "cov_95": round(cov95, 4),
        "mean_std": round(float(np.mean(pred_std)), 5),
        "mean_std_vec": [round(float(x), 5) for x in pred_std.mean(axis=0)],
        "spearman_err_std": round(rho, 4),
        "zupt_vel_norm": round(zupt_err_norm, 5) if zupt_err_norm is not None else None,
    }


def evaluate_v2_pipeline(dataset, split_name, detector, observer, device, batch_size=128, burn_in=4):
    """评估 Stage A 状态分类 + Stage B/C 速度均值与不确定性在各场景、状态分桶上的表现。"""
    import torch

    detector.eval()
    observer.eval()
    all_probs, all_states = [], []
    all_err, all_var, all_terrains = [], [], []
    with torch.no_grad():
        for batch in dataset.iter_batches(split_name, batch_size=batch_size, shuffle=False):
            sensor = torch.as_tensor(batch["sensor"], device=device)
            moe = torch.as_tensor(batch["moe"], device=device)
            adiff = torch.as_tensor(batch["action_diff"], device=device)
            state_probs = torch.sigmoid(detector(sensor, moe))
            pred = observer(sensor, moe, state_probs, action_diff=adiff)

            p_valid = state_probs[:, burn_in:].cpu().numpy().reshape(-1, len(STATE_NAMES))
            g_valid = batch["states"][:, burn_in:].reshape(-1, len(STATE_NAMES))
            err = (pred["vel_body"][:, burn_in:].cpu().numpy() - batch["vel_body"][:, burn_in:])
            var = pred["var_vel"][:, burn_in:].cpu().numpy()

            steps_valid = sensor.shape[1] - burn_in
            terrains_flat = np.repeat(np.asarray(batch["terrain"]), steps_valid)

            all_probs.append(p_valid)
            all_states.append(g_valid)
            all_err.append(err.reshape(-1, 3))
            all_var.append(var.reshape(-1, 3))
            all_terrains.append(terrains_flat)

    probs_cat = np.concatenate(all_probs, axis=0)
    states_cat = np.concatenate(all_states, axis=0)
    err_cat = np.concatenate(all_err, axis=0)
    var_cat = np.concatenate(all_var, axis=0)
    terrains_cat = np.concatenate(all_terrains, axis=0)

    thresholds = detector.state_thresholds.detach().cpu().numpy().tolist() if hasattr(detector, "state_thresholds") else None
    state_cls = _classification_metrics(probs_cat, states_cat, thresholds=thresholds)
    overall = _compute_bucket_stats(err_cat, var_cat, states_cat[:, 0])

    per_terrain = {}
    for terrain in sorted(set(terrains_cat.tolist())):
        mask = terrains_cat == terrain
        per_terrain[terrain] = _compute_bucket_stats(err_cat[mask], var_cat[mask], states_cat[mask, 0])

    any_special = states_cat.max(axis=1) >= 0.5
    regimes = {
        "normal_walking": ~any_special,
        "zupt": states_cat[:, 0] >= 0.5,
        "slip": states_cat[:, 1] >= 0.5,
        "stalled": states_cat[:, 2] >= 0.5,
        "unstable": states_cat[:, 3] >= 0.5,
        "any_failure": (states_cat[:, 1] >= 0.5) | (states_cat[:, 2] >= 0.5) | (states_cat[:, 3] >= 0.5),
    }
    per_regime = {}
    for rname, rmask in regimes.items():
        if np.any(rmask):
            per_regime[rname] = _compute_bucket_stats(err_cat[rmask], var_cat[rmask], states_cat[rmask, 0])

    normal_std = per_regime.get("normal_walking", {}).get("mean_std")
    failure_std = per_regime.get("any_failure", {}).get("mean_std")
    flat_std = per_terrain.get("flat", {}).get("mean_std")
    hard_stds = [
        per_terrain[t]["mean_std"]
        for t in ("slippery_low_friction", "steep_stairs", "blocked_wall", "push_disturbance")
        if t in per_terrain and per_terrain[t].get("frames", 0) > 0
    ]
    ratios = {}
    if normal_std and failure_std:
        ratios["failure_over_normal_std"] = round(failure_std / max(normal_std, 1e-6), 4)
    if flat_std and hard_stds:
        ratios["hard_over_flat_std"] = round(float(np.mean(hard_stds)) / max(flat_std, 1e-6), 4)

    return {
        "stage_a": state_cls,
        "overall": overall,
        "per_terrain": per_terrain,
        "per_regime": per_regime,
        "ratios": ratios,
    }


def train_v2_pipeline(
    dataset_dir,
    output_dir,
    *,
    window_size=40,
    train_stride=8,
    eval_stride=16,
    batch_size=128,
    epochs_a=25,
    epochs_b=35,
    epochs_c=25,
    lr_a=1e-3,
    lr_b=1e-3,
    lr_c=1.5e-3,
    weight_decay=1e-3,
    beta_nll=0.5,
    huber_delta=0.15,
    use_moe=True,
    moe_dropout=0.15,
    transformer_dropout=0.15,
    gravity_aug_deg=2.0,
    sensor_jitter=1.0,
    freeze_vel_in_stage_c=True,
    ranking_weight=0.0,
    burn_in=4,
    seed=20261204,
    device=None,
):
    """运行 Stage A -> Stage B -> Stage C 三阶段解耦训练并输出完整诊断与消融指标。"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    dataset = CurriculumSequenceDataset(
        dataset_dir,
        window_size=window_size,
        train_stride=train_stride,
        eval_stride=eval_stride,
        seed=seed,
        use_moe=use_moe,
    )
    pos_weights_np, pos_rates = dataset.state_pos_weights(burn_in=burn_in)
    pos_weights = torch.as_tensor(pos_weights_np, device=device)

    detector = build_stage_a_detector(use_moe=use_moe, moe_dropout=moe_dropout).to(device)
    detector.set_normalization(dataset.sensor_mean, dataset.sensor_std, dataset.moe_mean, dataset.moe_std)
    observer = build_v2_motion_observer(
        max_len=max(64, window_size + 8),
        dropout=transformer_dropout,
        use_moe=use_moe,
        moe_dropout=moe_dropout,
    ).to(device)
    observer.set_normalization(dataset.sensor_mean, dataset.sensor_std, dataset.moe_mean, dataset.moe_std)

    history = {
        "dataset_summary": {
            "train_episodes": len(dataset.splits["train"]),
            "cal_episodes": len(dataset.splits["cal"]),
            "val_episodes": len(dataset.splits["val"]),
            "train_windows": len(dataset.samples["train"]),
            "cal_windows": len(dataset.samples["cal"]),
            "val_windows": len(dataset.samples["val"]),
            "pos_rates_train": {name: round(r, 5) for name, r in zip(STATE_NAMES, pos_rates)},
            "pos_weights": {name: round(float(w), 3) for name, w in zip(STATE_NAMES, pos_weights_np)},
        },
        "stage_a": [],
        "stage_b": [],
        "stage_c": [],
    }

    # ========================= Stage A：状态先验探测器训练 =========================
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    opt_a = torch.optim.AdamW(detector.parameters(), lr=lr_a, weight_decay=weight_decay)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=max(epochs_a, 1))
    best_macro_f1 = -1.0
    stage_a_path = out / "stage_a_best.pt"

    for epoch in range(1, epochs_a + 1):
        detector.train()
        train_losses = []
        for batch in dataset.iter_batches("train", batch_size=batch_size, rng=rng, shuffle=True):
            sensor = augment_gravity_tilt(
                torch.as_tensor(batch["sensor"], device=device),
                max_deg=gravity_aug_deg,
                sensor_jitter=sensor_jitter,
            )
            moe = torch.as_tensor(batch["moe"], device=device)
            targets = torch.as_tensor(batch["states"], device=device)
            logits = detector(sensor, moe)[:, burn_in:]
            loss = bce(logits, targets[:, burn_in:])
            opt_a.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(detector.parameters(), 1.0)
            opt_a.step()
            train_losses.append(float(loss.detach()))
        sched_a.step()

        detector.eval()
        val_losses, val_probs, val_targets = [], [], []
        with torch.no_grad():
            for batch in dataset.iter_batches("val", batch_size=batch_size, shuffle=False):
                sensor = torch.as_tensor(batch["sensor"], device=device)
                moe = torch.as_tensor(batch["moe"], device=device)
                targets = torch.as_tensor(batch["states"], device=device)
                logits = detector(sensor, moe)[:, burn_in:]
                val_losses.append(float(bce(logits, targets[:, burn_in:])))
                val_probs.append(torch.sigmoid(logits).cpu().numpy().reshape(-1, len(STATE_NAMES)))
                val_targets.append(batch["states"][:, burn_in:].reshape(-1, len(STATE_NAMES)))
        cls_metrics = _classification_metrics(np.concatenate(val_probs, axis=0), np.concatenate(val_targets, axis=0))
        rec_a = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(train_losses)), 5),
            "val_loss": round(float(np.mean(val_losses)), 5),
            **cls_metrics,
        }
        history["stage_a"].append(rec_a)
        if cls_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = cls_metrics["macro_f1"]
            torch.save(detector.state_dict(), stage_a_path)

    detector.load_state_dict(torch.load(stage_a_path, map_location=device, weights_only=True))
    for param in detector.parameters():
        param.requires_grad = False
    detector.eval()

    # 在独立 cal 校准集逐类搜索最优概率阈值，避免误用 0.5 损害正样本准确率
    cal_probs, cal_targets = [], []
    with torch.no_grad():
        for batch in dataset.iter_batches("cal", batch_size=batch_size, shuffle=False):
            sensor = torch.as_tensor(batch["sensor"], device=device)
            moe = torch.as_tensor(batch["moe"], device=device)
            cal_probs.append(torch.sigmoid(detector(sensor, moe)[:, burn_in:]).cpu().numpy().reshape(-1, len(STATE_NAMES)))
            cal_targets.append(batch["states"][:, burn_in:].reshape(-1, len(STATE_NAMES)))
    tuned_thresholds = _tune_thresholds_on_cal(np.concatenate(cal_probs, axis=0), np.concatenate(cal_targets, axis=0))
    detector.set_thresholds(tuned_thresholds)
    torch.save(detector.state_dict(), stage_a_path)
    history["dataset_summary"]["tuned_thresholds"] = {
        name: round(t, 3) for name, t in zip(STATE_NAMES, tuned_thresholds)
    }

    # ========================= Stage B：速度均值因果 Transformer =========================
    opt_b = torch.optim.AdamW(observer.parameters(), lr=lr_b, weight_decay=weight_decay)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=max(epochs_b, 1))
    best_val_rmse = float("inf")
    stage_b_path = out / "stage_b_best.pt"

    for epoch in range(1, epochs_b + 1):
        observer.train()
        tr_huber, tr_zupt = [], []
        for batch in dataset.iter_batches("train", batch_size=batch_size, rng=rng, shuffle=True):
            sensor = augment_gravity_tilt(
                torch.as_tensor(batch["sensor"], device=device),
                max_deg=gravity_aug_deg,
                sensor_jitter=sensor_jitter,
            )
            moe = torch.as_tensor(batch["moe"], device=device)
            adiff = torch.as_tensor(batch["action_diff"], device=device)
            true_vel = torch.as_tensor(batch["vel_body"], device=device)
            true_zupt = torch.as_tensor(batch["states"][:, :, 0], device=device)

            with torch.no_grad():
                state_probs = torch.sigmoid(detector(sensor, moe))
            pred_vel = observer(sensor, moe, state_probs, action_diff=adiff)["vel_body"]
            huber = F.huber_loss(
                pred_vel[:, burn_in:], true_vel[:, burn_in:], delta=huber_delta, reduction="mean"
            )
            zupt_loss = (true_zupt[:, burn_in:] * (pred_vel[:, burn_in:] ** 2).sum(dim=-1)).mean()
            loss = huber + 0.25 * zupt_loss
            opt_b.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(observer.parameters(), 1.0)
            opt_b.step()
            tr_huber.append(float(huber.detach()))
            tr_zupt.append(float(zupt_loss.detach()))
        sched_b.step()

        observer.eval()
        val_huber, val_sq_err = [], []
        with torch.no_grad():
            for batch in dataset.iter_batches("val", batch_size=batch_size, shuffle=False):
                sensor = torch.as_tensor(batch["sensor"], device=device)
                moe = torch.as_tensor(batch["moe"], device=device)
                adiff = torch.as_tensor(batch["action_diff"], device=device)
                true_vel = torch.as_tensor(batch["vel_body"], device=device)
                state_probs = torch.sigmoid(detector(sensor, moe))
                pred_vel = observer(sensor, moe, state_probs, action_diff=adiff)["vel_body"]
                huber = F.huber_loss(
                    pred_vel[:, burn_in:], true_vel[:, burn_in:], delta=huber_delta, reduction="mean"
                )
                val_huber.append(float(huber))
                val_sq_err.append(float(((pred_vel[:, burn_in:] - true_vel[:, burn_in:]) ** 2).sum(dim=-1).mean()))
        val_rmse = float(np.sqrt(np.mean(val_sq_err)))
        history["stage_b"].append({
            "epoch": epoch,
            "train_huber": round(float(np.mean(tr_huber)), 5),
            "train_zupt_loss": round(float(np.mean(tr_zupt)), 5),
            "val_huber": round(float(np.mean(val_huber)), 5),
            "val_rmse": round(val_rmse, 5),
        })
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            torch.save(observer.state_dict(), stage_b_path)

    observer.load_state_dict(torch.load(stage_b_path, map_location=device, weights_only=True))

    # ========================= Stage C：结构化单调异方差 CovHead =========================
    if freeze_vel_in_stage_c:
        observer.freeze_backbone_and_vel()
        params_c = [p for p in observer.parameters() if p.requires_grad]
        opt_c = torch.optim.AdamW(params_c, lr=lr_c, weight_decay=weight_decay)
    else:
        cov_params = list(observer.cov_head.parameters()) + [
            observer.raw_w_slip,
            observer.raw_w_stall,
            observer.raw_w_unstable,
            observer.zupt_shrink_raw,
        ]
        cov_ids = {id(p) for p in cov_params}
        base_params = [p for p in observer.parameters() if id(p) not in cov_ids]
        opt_c = torch.optim.AdamW(
            [{"params": base_params, "lr": lr_c * 0.08}, {"params": cov_params, "lr": lr_c}],
            weight_decay=weight_decay,
        )
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=max(epochs_c, 1))
    best_val_nll = float("inf")
    stage_c_path = out / "stage_c_best.pt"

    for epoch in range(1, epochs_c + 1):
        observer.train()
        tr_nll = []
        for batch in dataset.iter_batches("train", batch_size=batch_size, rng=rng, shuffle=True):
            sensor = augment_gravity_tilt(
                torch.as_tensor(batch["sensor"], device=device),
                max_deg=gravity_aug_deg,
                sensor_jitter=sensor_jitter,
            )
            moe = torch.as_tensor(batch["moe"], device=device)
            adiff = torch.as_tensor(batch["action_diff"], device=device)
            true_vel = torch.as_tensor(batch["vel_body"], device=device)
            with torch.no_grad():
                state_probs = torch.sigmoid(detector(sensor, moe))
            pred = observer(
                sensor,
                moe,
                state_probs,
                action_diff=adiff,
                detach_cov_backbone=freeze_vel_in_stage_c,
            )
            vel_for_err = pred["vel_body"][:, burn_in:].detach() if freeze_vel_in_stage_c else pred["vel_body"][:, burn_in:]
            err2 = (vel_for_err - true_vel[:, burn_in:]) ** 2
            logvar = pred["logvar_vel"][:, burn_in:]
            var = pred["var_vel"][:, burn_in:]
            nll = 0.5 * (logvar + err2 / var)
            loss = ((var.detach() ** beta_nll) * nll).mean()

            if ranking_weight > 0.0:
                err_mag = torch.sqrt(err2.sum(dim=-1) + 1e-6).reshape(-1)
                std_mag = torch.sqrt(var.sum(dim=-1) + 1e-6).reshape(-1)
                perm = torch.randperm(len(err_mag), device=device)
                de = err_mag - err_mag[perm]
                ds = std_mag - std_mag[perm]
                pair_mask = torch.abs(de) > 0.025
                if pair_mask.any():
                    margin = torch.clamp(0.35 * torch.abs(de[pair_mask]), max=0.08)
                    rank_loss = F.relu(margin - torch.sign(de[pair_mask]) * ds[pair_mask]).mean()
                    loss = loss + ranking_weight * rank_loss

            if not freeze_vel_in_stage_c:
                vel_anchor = F.huber_loss(pred["vel_body"][:, burn_in:], true_vel[:, burn_in:], delta=huber_delta)
                loss = loss + 0.5 * vel_anchor

            opt_c.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(observer.parameters(), 1.0)
            opt_c.step()
            tr_nll.append(float(nll.mean().detach()))
        sched_c.step()

        eval_snap = evaluate_v2_pipeline(dataset, "val", detector, observer, device, batch_size=batch_size, burn_in=burn_in)
        val_nll_list = []
        with torch.no_grad():
            for batch in dataset.iter_batches("val", batch_size=batch_size, shuffle=False):
                sensor = torch.as_tensor(batch["sensor"], device=device)
                moe = torch.as_tensor(batch["moe"], device=device)
                adiff = torch.as_tensor(batch["action_diff"], device=device)
                true_vel = torch.as_tensor(batch["vel_body"], device=device)
                state_probs = torch.sigmoid(detector(sensor, moe))
                pred = observer(sensor, moe, state_probs, action_diff=adiff)
                err2 = (pred["vel_body"][:, burn_in:] - true_vel[:, burn_in:]) ** 2
                nll = 0.5 * (pred["logvar_vel"][:, burn_in:] + err2 / pred["var_vel"][:, burn_in:])
                val_nll_list.append(float(nll.mean()))
        val_nll = float(np.mean(val_nll_list))
        history["stage_c"].append({
            "epoch": epoch,
            "train_nll": round(float(np.mean(tr_nll)), 5),
            "val_nll": round(val_nll, 5),
            "val_nees_raw": eval_snap["overall"]["nees_3d"],
            "val_spearman": eval_snap["overall"]["spearman_err_std"],
            "failure_over_normal_std": eval_snap["ratios"].get("failure_over_normal_std"),
        })
        if val_nll < best_val_nll:
            best_val_nll = val_nll
            torch.save(observer.state_dict(), stage_c_path)

    observer.load_state_dict(torch.load(stage_c_path, map_location=device, weights_only=True))
    metrics_before_temp = evaluate_v2_pipeline(dataset, "val", detector, observer, device, batch_size=batch_size, burn_in=burn_in)

    # 在独立 cal 校准集闭式标定方差温度系数，不碰 val
    cal_eval = evaluate_v2_pipeline(dataset, "cal", detector, observer, device, batch_size=batch_size, burn_in=burn_in)
    raw_nees = max(cal_eval["overall"]["nees_3d"], 1e-4)
    temp_scale = float(np.clip(np.sqrt(raw_nees / 3.0), 0.2, 3.0))
    observer.set_cov_temp(temp_scale)
    metrics_after_temp = evaluate_v2_pipeline(dataset, "val", detector, observer, device, batch_size=batch_size, burn_in=burn_in)

    best_bundle_path = out / "best_v2.pt"
    torch.save({
        "detector": detector.state_dict(),
        "observer": observer.state_dict(),
        "config": {
            "window_size": window_size,
            "use_moe": use_moe,
            "moe_dropout": moe_dropout,
            "beta_nll": beta_nll,
            "freeze_vel_in_stage_c": freeze_vel_in_stage_c,
            "ranking_weight": ranking_weight,
            "temp_scale": round(temp_scale, 5),
            "burn_in": burn_in,
        },
    }, best_bundle_path)

    report = {
        "checkpoint": str(best_bundle_path),
        "temp_scale": round(temp_scale, 5),
        "cal_raw_nees": cal_eval["overall"]["nees_3d"],
        "val_before_temp": metrics_before_temp,
        "val_after_temp": metrics_after_temp,
    }
    (out / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2) + "\n")
    (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report
