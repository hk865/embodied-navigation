from __future__ import annotations

import math
from collections import deque
from typing import Sequence

import numpy as np
from scipy.spatial import cKDTree

from .models import (
    DoorwayEdge,
    FloorNode,
    RoomNode,
    StairEdge,
    _dedup_ordered,
    _infer_epoch,
    _segment_blocked_by_point,
    _select_representative_rgbs,
)


class _SceneGraphTopologyMixin:
    """Floor, room, and doorway topology partitioning, migration, and merge mixin."""

    def layout_door_edges(self, layout, *, floor_id=None, room_id=None):
        """仅投影两端均已观测的结构门，保持同房间对的多条门边。"""
        heights = {floor.floor_id: floor.z_m for floor in layout.floors}
        return tuple(
            DoorwayEdge(door.from_room, door.to_room, [*door.center_xy, heights[door.floor_id]],
                        door.width_m / 2, list(door.jamb_ids), door.doorway_id)
            for door in layout.doors if door.from_room and door.to_room
            and (floor_id is None or door.floor_id == floor_id)
            and (room_id is None or room_id in (door.from_room, door.to_room))
        )

    def _continuous_segments(
        self, kf_ids: Sequence[str], max_trajectory_gap_s: float
    ) -> list[list[int]]:
        """Split ordered keyframe indices into continuous trajectory segments."""
        if not kf_ids:
            return []
        segments: list[list[int]] = [[0]]
        prev_epoch = _infer_epoch(kf_ids[0], self.keyframe_epochs.get(kf_ids[0]))
        prev_stamp = self.keyframe_stamps.get(kf_ids[0])
        for idx in range(1, len(kf_ids)):
            kf = kf_ids[idx]
            epoch = _infer_epoch(kf, self.keyframe_epochs.get(kf))
            stamp = self.keyframe_stamps.get(kf)
            new_seg = False
            if epoch is not None and prev_epoch is not None and epoch != prev_epoch:
                new_seg = True
            elif (epoch is None) != (prev_epoch is None):
                new_seg = True
            elif stamp is not None and prev_stamp is not None:
                dt_ns = stamp - prev_stamp
                if dt_ns < 0 or (dt_ns * 1e-9) > max_trajectory_gap_s:
                    new_seg = True
            if new_seg:
                segments.append([idx])
            else:
                segments[-1].append(idx)
            prev_epoch = epoch
            prev_stamp = stamp
        return segments

    def _plateau_sample_indices(
        self,
        kf_ids: Sequence[str],
        pts_xyz: np.ndarray,
        segments: Sequence[Sequence[int]],
        max_floor_slope: float,
    ) -> list[int]:
        """Return deduplicated moving-sample indices with low local slope |dz/ds|."""
        flat_indices: list[int] = []
        min_step_xy = 0.15
        slope_baseline_m = 1.0
        for seg in segments:
            if not seg:
                continue
            kept = [seg[0]]
            for idx in seg[1:]:
                if float(np.linalg.norm(pts_xyz[idx, :2] - pts_xyz[kept[-1], :2])) >= min_step_xy:
                    kept.append(idx)
            if len(kept) == 1:
                continue
            for pos, idx in enumerate(kept):
                lo = pos
                ds_b = 0.0
                while lo > 0 and ds_b < slope_baseline_m:
                    lo -= 1
                    ds_b += float(
                        np.linalg.norm(pts_xyz[kept[lo + 1], :2] - pts_xyz[kept[lo], :2])
                    )
                hi = pos
                ds_f = 0.0
                while hi < len(kept) - 1 and ds_f < slope_baseline_m:
                    hi += 1
                    ds_f += float(
                        np.linalg.norm(pts_xyz[kept[hi], :2] - pts_xyz[kept[hi - 1], :2])
                    )
                sb = (
                    abs(float(pts_xyz[idx, 2] - pts_xyz[kept[lo], 2])) / ds_b
                    if ds_b >= 0.5
                    else None
                )
                sf = (
                    abs(float(pts_xyz[kept[hi], 2] - pts_xyz[idx, 2])) / ds_f
                    if ds_f >= 0.5
                    else None
                )
                side_slopes = [s for s in (sb, sf) if s is not None]
                if not side_slopes:
                    continue
                if min(side_slopes) <= max_floor_slope:
                    flat_indices.append(idx)
        return flat_indices

    def segment_floors(
        self,
        z_bin_m: float = 0.25,
        floor_sep_m: float = 1.8,
        level_band_m: float = 0.65,
        *,
        min_floor_keyframes: int = 3,
        max_floor_slope: float = 0.03,
        min_floor_support_ratio: float = 0.20,
        max_trajectory_gap_s: float = 15.0,
    ) -> dict[str, FloorNode]:
        if z_bin_m <= 0.0 or floor_sep_m <= 0.0 or level_band_m <= 0.0:
            raise ValueError("z_bin_m, floor_sep_m, and level_band_m must be positive")
        if min_floor_keyframes < 1 or max_floor_slope < 0.0 or not (0.0 <= min_floor_support_ratio <= 1.0):
            raise ValueError("invalid floor plateau parameters")
        self._floor_params = {
            "z_bin_m": float(z_bin_m),
            "floor_sep_m": float(floor_sep_m),
            "level_band_m": float(level_band_m),
            "min_floor_keyframes": int(min_floor_keyframes),
            "max_floor_slope": float(max_floor_slope),
            "min_floor_support_ratio": float(min_floor_support_ratio),
            "max_trajectory_gap_s": float(max_trajectory_gap_s),
        }

        self.floors = {}
        self.stairs = []
        kf_ids = list(self.keyframe_poses.keys())
        self._segmented_keyframe_ids = set(kf_ids)
        if not kf_ids:
            return self.floors

        pts_xyz = np.array([self.keyframe_poses[k][:3, 3] for k in kf_ids], dtype=np.float64)
        zs = pts_xyz[:, 2]
        segments = self._continuous_segments(kf_ids, max_trajectory_gap_s)
        plateau_indices = self._plateau_sample_indices(kf_ids, pts_xyz, segments, max_floor_slope)

        peaks: list[float] = []
        if plateau_indices:
            plateau_zs = zs[plateau_indices]
            z_ref = float(np.min(plateau_zs))
            bin_indices = np.unique(np.floor((plateau_zs - z_ref) / z_bin_m).astype(np.int64))
            half_win = max(z_bin_m, 0.5 * level_band_m)

            # Refine every candidate peak first so NMS uses true medians (Z-shift invariant).
            candidates: list[tuple[int, float, float]] = []
            for b in bin_indices:
                center = z_ref + (float(b) + 0.5) * z_bin_m
                support = int(np.sum(np.abs(plateau_zs - center) <= half_win))
                in_band = plateau_zs[np.abs(plateau_zs - center) <= level_band_m]
                refined = float(np.median(in_band)) if len(in_band) > 0 else center
                candidates.append((support, -(refined - z_ref), refined))
            candidates.sort(reverse=True)

            max_support = candidates[0][0]
            min_support = max(
                min_floor_keyframes,
                int(math.ceil(min_floor_support_ratio * max_support)),
            )

            for support, _, refined in candidates:
                if support < min_support:
                    continue
                if any(abs(refined - p) < floor_sep_m for p in peaks):
                    continue
                peaks.append(refined)

        if not peaks:
            peaks = [float(np.median(zs))]
        peaks.sort()

        raw_assignments: list[int | None] = []
        for z in zs:
            diffs = [abs(float(z) - p) for p in peaks]
            best_idx = int(np.argmin(diffs))
            raw_assignments.append(best_idx if diffs[best_idx] <= level_band_m else None)

        active_peak_indices = sorted({idx for idx in raw_assignments if idx is not None})
        peak_to_floor_id: dict[int, str] = {}
        for level_idx, peak_idx in enumerate(active_peak_indices):
            floor_id = f"f{level_idx}"
            peak_to_floor_id[peak_idx] = floor_id
            member_indices = [i for i, a in enumerate(raw_assignments) if a == peak_idx]
            member_kfs = [kf_ids[i] for i in member_indices]
            member_zs = zs[member_indices]
            self.floors[floor_id] = FloorNode(
                floor_id=floor_id,
                level_index=level_idx,
                z_mean_m=float(np.mean(member_zs)),
                z_min_m=float(np.min(member_zs)),
                z_max_m=float(np.max(member_zs)),
                keyframe_ids=member_kfs,
            )

        floor_seq = [
            peak_to_floor_id[a] if a is not None else None for a in raw_assignments
        ]
        # Never bridge across epoch or time discontinuities.
        for seg in segments:
            last_floor: str | None = None
            last_floor_idx: int | None = None
            for idx in seg:
                fl_id = floor_seq[idx]
                if fl_id is None:
                    continue
                if last_floor is not None and fl_id != last_floor and last_floor_idx is not None:
                    seg_kfs = [kf_ids[k] for k in range(last_floor_idx, idx + 1)]
                    start_xyz = self.keyframe_poses[seg_kfs[0]][:3, 3].tolist()
                    end_xyz = self.keyframe_poses[seg_kfs[-1]][:3, 3].tolist()
                    self.stairs.append(
                        StairEdge(
                            edge_id=f"stair_{len(self.stairs):02d}",
                            from_floor=last_floor,
                            to_floor=fl_id,
                            keyframe_ids=seg_kfs,
                            start_xyz=start_xyz,
                            end_xyz=end_xyz,
                        )
                    )
                last_floor = fl_id
                last_floor_idx = idx

        return self.floors

    def _compute_room_geometry(
        self, keyframe_ids: Sequence[str]
    ) -> tuple[list[float], list[float], list[float], float]:
        pts = np.array(
            [self.keyframe_poses[k][:3, 3] for k in keyframe_ids if k in self.keyframe_poses],
            dtype=np.float64,
        )
        if len(pts) == 0:
            return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0
        clrs = [
            self.keyframe_clearances[k]
            for k in keyframe_ids
            if k in self.keyframe_clearances and math.isfinite(self.keyframe_clearances[k])
        ]
        clearance_m = float(np.mean(clrs)) if clrs else 0.0
        return (
            np.mean(pts, axis=0).tolist(),
            np.min(pts, axis=0).tolist(),
            np.max(pts, axis=0).tolist(),
            clearance_m,
        )

    @staticmethod
    def _connected_components(
        nodes: Sequence[str], adj: dict[str, set[str]]
    ) -> list[list[str]]:
        allowed = set(nodes)
        visited: set[str] = set()
        components: list[list[str]] = []
        for start in nodes:
            if start in visited:
                continue
            comp: list[str] = []
            queue = deque([start])
            visited.add(start)
            while queue:
                cur = queue.popleft()
                comp.append(cur)
                for nbr in adj.get(cur, ()):
                    if nbr in allowed and nbr not in visited:
                        visited.add(nbr)
                        queue.append(nbr)
            components.append(comp)
        return components

    def _los_unblocked_by_sectors(
        self, u: str, v: str, pu: np.ndarray, pv: np.ndarray, dist: float
    ) -> bool:
        if dist < 1e-6:
            return True
        d_xy = pv - pu
        for kf_id, delta in ((u, d_xy), (v, -d_xy)):
            sectors = self.keyframe_sector_clearances.get(kf_id)
            if sectors is None:
                continue
            rot_2d = self.keyframe_poses[kf_id][:2, :2]
            d_body = rot_2d.T @ delta
            ang = math.atan2(float(d_body[1]), float(d_body[0])) + math.pi
            n_sec = int(sectors.size)
            sec = min(n_sec - 1, max(0, int(ang / (2.0 * math.pi) * n_sec)))
            sec_dist = float(sectors[sec])
            if math.isfinite(sec_dist) and sec_dist < 0.85 * dist:
                return False
        return True

    def _edge_free_space_ok(
        self,
        u: str,
        v: str,
        pu: np.ndarray,
        pv: np.ndarray,
        dist: float,
        c_u: float | None,
        c_v: float | None,
        is_traj_adj: bool,
    ) -> bool:
        if c_u is None or c_v is None:
            return False
        if is_traj_adj:
            if dist >= 0.95 * (c_u + c_v):
                return False
            if dist > min(c_u, c_v) and not self._los_unblocked_by_sectors(u, v, pu, pv, dist):
                return False
            return True
        if dist >= 0.75 * (c_u + c_v):
            return False
        return self._los_unblocked_by_sectors(u, v, pu, pv, dist)

    def _build_floor_proximity(
        self,
        kfs: Sequence[str],
        link_radius_m: float,
    ) -> tuple[np.ndarray, dict[str, int], dict[str, set[str]], list[tuple[int, int, float]]]:
        pts_xy = np.array([self.keyframe_poses[k][:2, 3] for k in kfs], dtype=np.float64)
        idx_map = {k: i for i, k in enumerate(kfs)}
        adj: dict[str, set[str]] = {k: set() for k in kfs}
        pair_dists: list[tuple[int, int, float]] = []
        if len(kfs) >= 2:
            tree = cKDTree(pts_xy)
            pairs = tree.query_pairs(r=link_radius_m, output_type="ndarray")
            for i, j in pairs:
                ii, jj = int(i), int(j)
                dist = float(np.linalg.norm(pts_xy[jj] - pts_xy[ii]))
                u, v = kfs[ii], kfs[jj]
                adj[u].add(v)
                adj[v].add(u)
                pair_dists.append((ii, jj, dist))
        return pts_xy, idx_map, adj, pair_dists

    def _segment_id_map(self) -> dict[str, int]:
        all_kfs = list(self.keyframe_poses.keys())
        max_gap = float(self._floor_params.get("max_trajectory_gap_s", 15.0))
        segments = self._continuous_segments(all_kfs, max_gap)
        seg_id: dict[str, int] = {}
        for s_idx, seg in enumerate(segments):
            for idx in seg:
                seg_id[all_kfs[idx]] = s_idx
        return seg_id

    def _build_doorways_for_floor(
        self,
        kfs: Sequence[str],
        kf_to_room: dict[str, str],
        bottlenecks: Sequence[str],
        adj: dict[str, set[str]],
        clr: dict[str, float | None],
        kf_order: dict[str, int],
        seg_id_map: dict[str, int],
        link_radius_m: float,
    ) -> list[DoorwayEdge]:
        bottleneck_set = set(bottlenecks)
        pair_clusters: dict[tuple[str, str], list[list[str]]] = {}

        def _record_transition(ra: str, rb: str, anchors: list[str]) -> None:
            if not anchors or ra == rb:
                return
            pair = (ra, rb) if ra < rb else (rb, ra)
            clusters = pair_clusters.setdefault(pair, [])
            pts = np.array([self.keyframe_poses[k][:3, 3] for k in anchors], dtype=np.float64)
            center = np.mean(pts, axis=0)
            for existing in clusters:
                ex_pts = np.array(
                    [self.keyframe_poses[k][:3, 3] for k in existing], dtype=np.float64
                )
                if float(np.linalg.norm(center - np.mean(ex_pts, axis=0))) <= link_radius_m:
                    existing.extend(anchors)
                    return
            clusters.append(list(anchors))

        # 1) Trajectory-order transitions connect consecutive rooms along the path.
        last_room: str | None = None
        last_seg: int | None = None
        pending_bns: list[str] = []
        for k in sorted(kfs, key=lambda item: kf_order.get(item, 0)):
            cur_seg = seg_id_map.get(k)
            if cur_seg != last_seg:
                last_room = None
                pending_bns = []
                last_seg = cur_seg
            if k in kf_to_room:
                curr_room = kf_to_room[k]
                if last_room is not None and curr_room != last_room and pending_bns:
                    _record_transition(last_room, curr_room, pending_bns)
                last_room = curr_room
                pending_bns = []
            elif k in bottleneck_set and last_room is not None:
                pending_bns.append(k)

        # 2) Multi-source BFS on the bottleneck subgraph handles out-of-order/branched contacts
        # without generating all-pairs cliques along narrow corridors.
        owner: dict[str, str] = {}
        queue: deque[str] = deque()
        for b in bottlenecks:
            touched = sorted({kf_to_room[n] for n in adj.get(b, ()) if n in kf_to_room})
            if len(touched) == 1:
                owner[b] = touched[0]
                queue.append(b)
            elif len(touched) >= 2:
                # Single bottleneck directly bridges multiple rooms; connect closest pair(s)
                # only if no trajectory transition already links those rooms.
                ranked = sorted(
                    touched,
                    key=lambda rid: min(
                        float(
                            np.linalg.norm(
                                self.keyframe_poses[b][:2, 3] - self.keyframe_poses[rk][:2, 3]
                            )
                        )
                        for rk in adj[b]
                        if kf_to_room.get(rk) == rid
                    ),
                )
                owner[b] = ranked[0]
                queue.append(b)
                for other in ranked[1:]:
                    pair = (ranked[0], other) if ranked[0] < other else (other, ranked[0])
                    if pair not in pair_clusters:
                        _record_transition(ranked[0], other, [b])

        while queue:
            cur = queue.popleft()
            cur_owner = owner[cur]
            for nbr in sorted(adj.get(cur, ()), key=lambda item: kf_order.get(item, 0)):
                if nbr not in bottleneck_set:
                    continue
                if nbr not in owner:
                    owner[nbr] = cur_owner
                    queue.append(nbr)
                elif owner[nbr] != cur_owner:
                    ra, rb = owner[nbr], cur_owner
                    pair = (ra, rb) if ra < rb else (rb, ra)
                    if pair not in pair_clusters:
                        _record_transition(ra, rb, [cur, nbr])

        edges: list[DoorwayEdge] = []
        for (ra, rb), clusters in sorted(pair_clusters.items()):
            for anchors in clusters:
                ordered = sorted(_dedup_ordered(anchors), key=lambda item: kf_order.get(item, 0))
                gw_pts = np.array(
                    [self.keyframe_poses[b][:3, 3] for b in ordered], dtype=np.float64
                )
                gw_xyz = np.mean(gw_pts, axis=0).tolist()
                clrs = [clr[b] for b in ordered if clr.get(b) is not None]
                gw_clr = float(min(clrs)) if clrs else 0.0
                edges.append(
                    DoorwayEdge(
                        room_a=ra,
                        room_b=rb,
                        gateway_xyz=gw_xyz,
                        clearance_m=gw_clr,
                        bottleneck_anchor_ids=ordered,
                    )
                )
        return edges

    def partition_rooms(
        self,
        doorway_clearance_m: float = 0.85,
        link_radius_m: float = 2.5,
        min_room_keyframes: int = 2,
        max_rep_images: int = 4,
    ) -> dict[str, RoomNode]:
        if doorway_clearance_m < 0.0 or link_radius_m <= 0.0 or min_room_keyframes < 1:
            raise ValueError("invalid room partitioning parameters")
        if max_rep_images < 0:
            raise ValueError("max_rep_images must be nonnegative")
        self._room_params = {
            "doorway_clearance_m": float(doorway_clearance_m),
            "link_radius_m": float(link_radius_m),
            "min_room_keyframes": int(min_room_keyframes),
            "max_rep_images": int(max_rep_images),
        }

        if not self.floors and self.keyframe_poses:
            self.segment_floors(**self._floor_params)

        self.rooms = {}
        self.doorways = []
        kf_order = {kf_id: idx for idx, kf_id in enumerate(self.keyframe_poses.keys())}
        seg_id_map = self._segment_id_map()

        for floor_id, floor in sorted(
            self.floors.items(), key=lambda kv: kv[1].level_index
        ):
            kfs = [k for k in floor.keyframe_ids if k in self.keyframe_poses]
            if not kfs:
                continue
            clr: dict[str, float | None] = {
                k: self.keyframe_clearances.get(k) for k in kfs
            }
            bottlenecks = [
                k for k in kfs if clr[k] is not None and clr[k] < doorway_clearance_m
            ]
            wide = [
                k for k in kfs if clr[k] is not None and clr[k] >= doorway_clearance_m
            ]
            wide_set = set(wide)

            pts_xy, _, adj, pair_dists = self._build_floor_proximity(kfs, link_radius_m)

            bn_xy = (
                np.array([self.keyframe_poses[b][:2, 3] for b in bottlenecks], dtype=np.float64)
                if bottlenecks
                else None
            )
            bn_tree = cKDTree(bn_xy) if bn_xy is not None and len(bn_xy) > 0 else None

            wide_adj: dict[str, set[str]] = {k: set() for k in wide}
            for i, j, dist in pair_dists:
                u, v = kfs[i], kfs[j]
                if u not in wide_set or v not in wide_set:
                    continue
                pu, pv = pts_xy[i], pts_xy[j]
                is_traj_adj = (
                    abs(kf_order[u] - kf_order[v]) == 1
                    and seg_id_map.get(u) == seg_id_map.get(v)
                )
                if not self._edge_free_space_ok(
                    u, v, pu, pv, dist, clr[u], clr[v], is_traj_adj
                ):
                    continue
                if bn_tree is not None:
                    mid = 0.5 * (pu + pv)
                    cand_bns = bn_tree.query_ball_point(mid, r=0.5 * dist + doorway_clearance_m)
                    if any(
                        _segment_blocked_by_point(pu, pv, bn_xy[b_idx], doorway_clearance_m)
                        for b_idx in cand_bns
                    ):
                        continue
                wide_adj[u].add(v)
                wide_adj[v].add(u)

            raw_comps = self._connected_components(wide, wide_adj)
            valid_comps = [c for c in raw_comps if len(c) >= min_room_keyframes]

            # Fallback only when no clearance measurements exist on the floor at all.
            has_any_clearance = any(clr[k] is not None for k in kfs)
            if not valid_comps and not has_any_clearance and len(kfs) >= min_room_keyframes:
                valid_comps = [
                    c for c in self._connected_components(kfs, adj) if len(c) >= min_room_keyframes
                ]

            for comp in valid_comps:
                comp.sort(key=lambda k: kf_order.get(k, 0))
            valid_comps.sort(key=lambda c: (kf_order.get(c[0], 0), c[0]))

            floor_rooms: dict[str, RoomNode] = {}
            for idx, comp in enumerate(valid_comps, start=1):
                room_id = f"{floor_id}_room_{idx:02d}"
                centroid, bmin, bmax, mean_clr = self._compute_room_geometry(comp)
                rep_rgbs = _select_representative_rgbs(
                    comp, self.keyframe_rgb_paths, max_rep_images
                )
                room = RoomNode(
                    room_id=room_id,
                    floor_id=floor_id,
                    alias=room_id,
                    anchor_keyframe_ids=list(comp),
                    representative_rgb_paths=rep_rgbs,
                    centroid_xyz=centroid,
                    bounds_min_xyz=bmin,
                    bounds_max_xyz=bmax,
                    clearance_m=mean_clr,
                    merged_aliases=[],
                )
                floor_rooms[room_id] = room
                self.rooms[room_id] = room

            if bottlenecks and len(floor_rooms) >= 2:
                kf_to_room = {
                    k: rid for rid, room in floor_rooms.items() for k in room.anchor_keyframe_ids
                }
                self.doorways.extend(
                    self._build_doorways_for_floor(
                        kfs=kfs,
                        kf_to_room=kf_to_room,
                        bottlenecks=bottlenecks,
                        adj=adj,
                        clr=clr,
                        kf_order=kf_order,
                        seg_id_map=seg_id_map,
                        link_radius_m=link_radius_m,
                    )
                )

        for obj in self.objects.values():
            obj.room_id = self._resolve_room_for_keyframe(
                obj.anchor_keyframe_id, obj.world_center_xyz
            )

        return self.rooms

    def _resolve_room_for_keyframe(
        self, anchor_keyframe_id: str, world_xyz: Sequence[float]
    ) -> str | None:
        for room_id in sorted(self.rooms):
            if anchor_keyframe_id in self.rooms[room_id].anchor_keyframe_ids:
                return room_id
        owner_floor = None
        for floor in self.floors.values():
            if anchor_keyframe_id in floor.keyframe_ids:
                owner_floor = floor.floor_id
                break
        if owner_floor is None:
            return None
        same_floor_rooms = [
            r for r in self.rooms.values() if r.floor_id == owner_floor
        ]
        if not same_floor_rooms:
            return None
        nearest = min(
            same_floor_rooms,
            key=lambda r: (math.dist(world_xyz, r.centroid_xyz), r.room_id),
        )
        return nearest.room_id

    def _recompute_doorway_geometry(self, edge: DoorwayEdge) -> None:
        valid = [k for k in edge.bottleneck_anchor_ids if k in self.keyframe_poses]
        if valid:
            pts = np.array([self.keyframe_poses[k][:3, 3] for k in valid], dtype=np.float64)
            edge.gateway_xyz = np.mean(pts, axis=0).tolist()
            clrs = [
                self.keyframe_clearances[k]
                for k in valid
                if k in self.keyframe_clearances and math.isfinite(self.keyframe_clearances[k])
            ]
            if clrs:
                edge.clearance_m = float(min(clrs))

    def _floors_or_stairs_need_recompute(
        self,
        changed_kfs: set[str],
        prev_poses: dict[str, np.ndarray],
        new_kfs: set[str],
    ) -> bool:
        if new_kfs:
            return True
        if not self.floors:
            return bool(self.keyframe_poses)
        floor_sep_m = float(self._floor_params["floor_sep_m"])
        level_band_m = float(self._floor_params["level_band_m"])

        for k in changed_kfs:
            if k in prev_poses and abs(float(self.keyframe_poses[k][2, 3] - prev_poses[k][2, 3])) > 0.25:
                return True

        z_means: list[float] = []
        for floor in self.floors.values():
            zs = [
                float(self.keyframe_poses[k][2, 3])
                for k in floor.keyframe_ids
                if k in self.keyframe_poses
            ]
            if not zs:
                continue
            if max(zs) - min(zs) > 2.2 * level_band_m:
                return True
            z_means.append(float(np.mean(zs)))
        z_means.sort()
        for i in range(len(z_means) - 1):
            if z_means[i + 1] - z_means[i] < floor_sep_m:
                return True

        for stair in self.stairs:
            if stair.from_floor == stair.to_floor:
                return True
            valid_kfs = [k for k in stair.keyframe_ids if k in self.keyframe_poses]
            if len(valid_kfs) >= 2:
                dz = abs(
                    float(self.keyframe_poses[valid_kfs[-1]][2, 3])
                    - float(self.keyframe_poses[valid_kfs[0]][2, 3])
                )
                if dz < 0.5 * floor_sep_m:
                    return True
        return False

    def _any_room_internally_disconnected(self) -> bool:
        link_radius_m = float(self._room_params["link_radius_m"])
        for room in self.rooms.values():
            kfs = [k for k in room.anchor_keyframe_ids if k in self.keyframe_poses]
            if len(kfs) <= 1:
                continue
            pts_xy = np.array([self.keyframe_poses[k][:2, 3] for k in kfs], dtype=np.float64)
            tree = cKDTree(pts_xy)
            adj: dict[str, set[str]] = {k: set() for k in kfs}
            for i, j in tree.query_pairs(r=link_radius_m, output_type="ndarray"):
                u, v = kfs[int(i)], kfs[int(j)]
                adj[u].add(v)
                adj[v].add(u)
            if len(self._connected_components(kfs, adj)) > 1:
                return True
        return False

    def _migrate_rooms_by_anchor_overlap(
        self, old_rooms: dict[str, RoomNode]
    ) -> list[dict[str, str]]:
        """Preserve old room IDs and aliases across re-partitioning via shared anchors."""
        if not old_rooms or not self.rooms:
            return []
        new_rooms = dict(self.rooms)
        old_sets = {rid: set(r.anchor_keyframe_ids) for rid, r in old_rooms.items()}
        new_sets = {rid: set(r.anchor_keyframe_ids) for rid, r in new_rooms.items()}

        matches: list[tuple[int, str, str]] = []
        for old_id, o_set in old_sets.items():
            for new_id, n_set in new_sets.items():
                overlap = len(o_set & n_set)
                if overlap > 0:
                    matches.append((overlap, old_id, new_id))
        matches.sort(key=lambda item: (-item[0], item[1], item[2]))

        assigned_old_to_new: dict[str, str] = {}
        primary_old_for_new: dict[str, str] = {}
        for _, old_id, new_id in matches:
            if old_id in assigned_old_to_new or new_id in primary_old_for_new:
                continue
            assigned_old_to_new[old_id] = new_id
            primary_old_for_new[new_id] = old_id

        # Secondary old rooms whose largest overlap falls into an already-claimed new room
        # represent drift-split rooms that merged during re-partitioning.
        merged_old_into_new: dict[str, list[str]] = {}
        for old_id in sorted(old_rooms):
            if old_id in assigned_old_to_new:
                continue
            best = max(
                ((len(old_sets[old_id] & new_sets[nid]), nid) for nid in new_sets),
                default=(0, ""),
                key=lambda x: (x[0], x[1]),
            )
            if best[0] > 0:
                merged_old_into_new.setdefault(best[1], []).append(old_id)

        used_ids: set[str] = set()
        new_to_final_id: dict[str, str] = {}
        for new_id in sorted(new_rooms):
            prim_old_id = primary_old_for_new.get(new_id)
            if prim_old_id is not None and prim_old_id not in used_ids:
                final_id = prim_old_id
            else:
                final_id = new_id
                if final_id in used_ids:
                    idx = 1
                    while f"{new_rooms[new_id].floor_id}_room_{idx:02d}" in used_ids:
                        idx += 1
                    final_id = f"{new_rooms[new_id].floor_id}_room_{idx:02d}"
            used_ids.add(final_id)
            new_to_final_id[new_id] = final_id

        migrated_rooms: dict[str, RoomNode] = {}
        merged_pairs: list[dict[str, str]] = []
        for new_id, new_room in new_rooms.items():
            final_id = new_to_final_id[new_id]
            prim_old_id = primary_old_for_new.get(new_id)
            prim_old = old_rooms.get(prim_old_id) if prim_old_id else None
            alias = final_id
            merged_aliases: list[str] = []
            if prim_old is not None:
                alias = (
                    prim_old.alias
                    if prim_old.alias != prim_old.room_id
                    else final_id
                )
                merged_aliases.extend(prim_old.merged_aliases)
            for sec_old_id in merged_old_into_new.get(new_id, ()):
                sec_old = old_rooms[sec_old_id]
                for candidate_alias in (sec_old.alias, *sec_old.merged_aliases):
                    if candidate_alias and candidate_alias != alias:
                        merged_aliases.append(candidate_alias)
                merged_pairs.append({"kept": final_id, "merged": sec_old_id})

            migrated_rooms[final_id] = RoomNode(
                room_id=final_id,
                floor_id=new_room.floor_id,
                alias=alias,
                anchor_keyframe_ids=list(new_room.anchor_keyframe_ids),
                representative_rgb_paths=list(new_room.representative_rgb_paths),
                centroid_xyz=list(new_room.centroid_xyz),
                bounds_min_xyz=list(new_room.bounds_min_xyz),
                bounds_max_xyz=list(new_room.bounds_max_xyz),
                clearance_m=new_room.clearance_m,
                merged_aliases=_dedup_ordered(merged_aliases),
            )

        self.rooms = migrated_rooms
        for edge in self.doorways:
            edge.room_a = new_to_final_id.get(edge.room_a, edge.room_a)
            edge.room_b = new_to_final_id.get(edge.room_b, edge.room_b)
            if edge.room_a > edge.room_b:
                edge.room_a, edge.room_b = edge.room_b, edge.room_a

        for obj in self.objects.values():
            obj.room_id = self._resolve_room_for_keyframe(
                obj.anchor_keyframe_id, obj.world_center_xyz
            )
        return merged_pairs

    def _merge_rooms(self, keep_id: str, drop_id: str) -> None:
        keep = self.rooms[keep_id]
        drop = self.rooms.pop(drop_id)
        keep.anchor_keyframe_ids = _dedup_ordered(
            [*keep.anchor_keyframe_ids, *drop.anchor_keyframe_ids]
        )
        max_rep = int(self._room_params.get("max_rep_images", 4))
        keep.representative_rgb_paths = _select_representative_rgbs(
            keep.anchor_keyframe_ids, self.keyframe_rgb_paths, max_rep
        )
        extra_aliases = [
            a
            for a in (drop.alias, *drop.merged_aliases)
            if a and a != keep.alias
        ]
        keep.merged_aliases = _dedup_ordered([*keep.merged_aliases, *extra_aliases])

        centroid, bmin, bmax, mean_clr = self._compute_room_geometry(
            keep.anchor_keyframe_ids
        )
        keep.centroid_xyz = centroid
        keep.bounds_min_xyz = bmin
        keep.bounds_max_xyz = bmax
        keep.clearance_m = mean_clr

        for obj in self.objects.values():
            if obj.room_id == drop_id:
                obj.room_id = keep_id

        remapped_doorways: list[DoorwayEdge] = []
        for edge in self.doorways:
            ra = keep_id if edge.room_a == drop_id else edge.room_a
            rb = keep_id if edge.room_b == drop_id else edge.room_b
            if ra == rb:
                continue
            if ra > rb:
                ra, rb = rb, ra
            remapped = DoorwayEdge(
                room_a=ra,
                room_b=rb,
                gateway_xyz=list(edge.gateway_xyz),
                clearance_m=edge.clearance_m,
                bottleneck_anchor_ids=list(edge.bottleneck_anchor_ids),
            )
            self._recompute_doorway_geometry(remapped)
            remapped_doorways.append(remapped)
        self.doorways = remapped_doorways
