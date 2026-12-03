"""每条轨迹独立落盘，按轨迹和采样来源分层后再切因果窗。"""

from bisect import bisect_right
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import shutil
from tempfile import mkdtemp

import numpy as np
from scipy.spatial.transform import Rotation

from .contract import CHANNELS, ProprioHistoryWindow, finite_array


def write_episode(directory, episode_id, terrain, policy, *, timestamp_ns, imu_accel, imu_gyro,
                  joint_pos, joint_vel, action, command, foot_contact, pos_world, quat_wxyz,
                  vel_body, slip, zupt, policy_latent=None, projected_gravity=None,
                  policy_gates=None, stalled=None, unstable=None):
    """将单条轨迹以独立目录和校验后的浮点数组形式原子写入磁盘。"""
    if not isinstance(episode_id, str) or episode_id in ("", ".", "..") or Path(episode_id).name != episode_id:
        raise ValueError("轨迹编号须为单个非空目录名")
    window = ProprioHistoryWindow(timestamp_ns, imu_accel, imu_gyro, joint_pos, joint_vel,
                                  action, command, foot_contact, policy_latent)
    n = len(window.timestamp_ns)
    quat = finite_array(quat_wxyz, (n, 4), "quat_wxyz")
    if not np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-4):
        raise ValueError("真值姿态须为单位四元数")
    data = {"timestamp_ns": window.timestamp_ns,
            "features": np.column_stack([getattr(window, field) for field in CHANNELS]).astype("f4"),
            "pos_world": finite_array(pos_world, (n, 3), "pos_world"),
            "quat_wxyz": quat, "vel_body": finite_array(vel_body, (n, 3), "vel_body").astype("f4")}
    binary_fields = [("slip", slip), ("zupt", zupt)]
    if stalled is not None:
        binary_fields.append(("stalled", stalled))
    if unstable is not None:
        binary_fields.append(("unstable", unstable))
    for name, values in binary_fields:
        label = finite_array(values, (n,), name)
        if np.any((label != 0) & (label != 1)):
            raise ValueError(f"{name} 需要二元标签")
        data[name] = label.astype("f4")
    if window.policy_latent is not None:
        data["policy_latent"] = window.policy_latent.astype("f4")
    if projected_gravity is not None:
        data["projected_gravity"] = finite_array(projected_gravity, (n, 3), "projected_gravity").astype("f4")
    if policy_gates is not None:
        gates = np.asarray(policy_gates)
        if gates.ndim != 2 or gates.shape[1] == 0:
            raise ValueError("策略门控权重需要二维非空通道")
        data["policy_gates"] = finite_array(gates, (n, gates.shape[1]), "policy_gates").astype("f4")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    dest = root / episode_id
    if dest.exists():
        raise FileExistsError(dest)
    staging = Path(mkdtemp(prefix=".partial-", dir=root))
    try:
        for name, arr in data.items():
            np.save(staging / name, arr, allow_pickle=False)
        meta = {"episode_id": episode_id, "terrain": terrain, "policy": policy, "frames": n}
        (staging / "episode.json").write_text(json.dumps(meta, ensure_ascii=False))
        staging.rename(dest)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return dest


def _quotas(groups, target, rng):
    """尽量使有重复观测的层在两侧均有轨迹，再分配余数。"""
    names = sorted(groups)
    sizes = np.array([len(groups[k]) for k in names])
    ideal = sizes * (target / sizes.sum())
    repeat = (sizes >= 2).astype(int)
    lower = repeat if repeat.sum() <= target else np.zeros_like(sizes)
    upper = sizes - repeat if (sizes - repeat).sum() >= target else sizes
    counts = np.clip(np.floor(ideal).astype(int), lower, upper)
    tie = rng.permutation(len(names))
    while counts.sum() != target:
        step = 1 if counts.sum() < target else -1
        candidates = tie[counts[tie] < upper[tie]] if step == 1 else tie[counts[tie] > lower[tie]]
        best = candidates[np.argmax(step * (ideal - counts)[candidates])]
        counts[best] += step
    return dict(zip(names, counts))


def split_episodes(records, val_fraction, seed):
    """先按策略分配验证名额，再在各策略内按地形分配完整轨迹。"""
    if not 0 < val_fraction < 1 or len(records) < 2:
        raise ValueError("需要至少两条轨迹，验证比例在零与一之间")
    policies = defaultdict(list)
    seen = set()
    for record in records:
        eid = record["episode_id"]
        if eid in seen:
            raise ValueError("重复轨迹编号")
        seen.add(eid)
        policies[record["policy"]].append(record)
    target = min(len(seen) - 1, max(1, round(len(seen) * val_fraction)))
    rng = np.random.default_rng(seed)
    val = set()
    for policy, count in _quotas(policies, target, rng).items():
        terrains = defaultdict(list)
        for record in policies[policy]:
            terrains[record["terrain"]].append(record["episode_id"])
        for terrain, slots in _quotas(terrains, count, rng).items():
            ids = rng.permutation(sorted(terrains[terrain]))
            val.update(ids[:slots].tolist())
    return sorted(seen - val), sorted(val)


def stratified_terrain_split(records, val_fraction, seed):
    """先按地形分配验证名额再按策略分层，保证每种样本数不少于2的地形都覆盖验证集。"""
    if not 0 < val_fraction < 1 or len(records) < 2:
        raise ValueError("需要至少两条轨迹，验证比例在零与一之间")
    terrains = defaultdict(list)
    seen = set()
    for record in records:
        eid = record["episode_id"]
        if eid in seen:
            raise ValueError("重复轨迹编号")
        seen.add(eid)
        terrains[record["terrain"]].append(record)
    target = min(len(seen) - 1, max(1, round(len(seen) * val_fraction)))
    rng = np.random.default_rng(seed)
    val = set()
    for terrain, count in _quotas(terrains, target, rng).items():
        if count <= 0:
            continue
        policies = defaultdict(list)
        for record in terrains[terrain]:
            policies[record["policy"]].append(record["episode_id"])
        for policy, slots in _quotas(policies, count, rng).items():
            if slots <= 0:
                continue
            ids = rng.permutation(sorted(policies[policy]))
            val.update(ids[:slots].tolist())
    return sorted(seen - val), sorted(val)


@lru_cache(maxsize=32)
def _arrays(path, use_latent):
    names = ["timestamp_ns", "features", "vel_body", "slip", "zupt", "pos_world", "quat_wxyz"]
    if use_latent:
        names.append("policy_latent")
    arrays = {k: np.load(path / f"{k}.npy", mmap_mode="r", allow_pickle=False) for k in names}
    t = arrays["timestamp_ns"]
    if t.ndim != 1 or not t.size or t.dtype.kind not in "iu" or t[0] < 0 or np.any(t[1:] <= t[:-1]):
        raise ValueError(f"{path.name} 的时间戳不满足因果顺序")
    if any(len(a) != len(t) for a in arrays.values()):
        raise ValueError(f"{path.name} 存在未对齐的序列")
    return arrays


class MotionWindowDataset:
    """内存映射读取传感历史及同一分片内的窗首、窗尾真值。"""

    def __init__(self, directory, window_size, split, val_fraction=0.2, seed=42, use_latent=False):
        self.root = Path(directory)
        if window_size < 2 or split not in ("train", "val"):
            raise ValueError("窗口需要至少两帧并指定训练或验证集")
        manifest = self.root / "manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()).get("status") in {"running", "failed"}:
            raise ValueError("采集尚未成功结束，不能从部分分片划分评测集")
        self.window_size = window_size
        self.use_latent = use_latent
        records = []
        for path in sorted(self.root.glob("*/episode.json")):
            if path.parent.name.startswith(".partial-"):
                continue
            meta = json.loads(path.read_text())
            if meta["episode_id"] != path.parent.name:
                raise ValueError("分片目录与轨迹编号不符")
            if meta["frames"] >= window_size:
                records.append(meta)
        train, val = split_episodes(records, val_fraction, seed)
        self.episode_ids = train if split == "train" else val
        lengths = {m["episode_id"]: m["frames"] for m in records}
        self.ends = np.cumsum([lengths[key] - window_size + 1 for key in self.episode_ids]).tolist()

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        ep = bisect_right(self.ends, index)
        a = _arrays(self.root / self.episode_ids[ep], self.use_latent)
        i = index - (self.ends[ep - 1] if ep else 0)
        j = i + self.window_size - 1
        rot = Rotation.from_quat(a["quat_wxyz"][[i, j]][:, [1, 2, 3, 0]])
        dp = rot[0].inv().apply(a["pos_world"][j] - a["pos_world"][i])
        dr = (rot[0].inv() * rot[1]).as_rotvec()
        sample = {key: a[key][j].copy() for key in ("vel_body", "zupt", "slip")}
        sample["features"] = a["features"][i:j + 1].copy()
        sample["delta_body"] = np.concatenate([dp, dr]).astype("f4")
        if self.use_latent:
            sample["policy_latent"] = a["policy_latent"][j].copy()
        return sample
