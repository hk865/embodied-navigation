"""Hierarchical memory tree with multi-parent support and global fallback."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from ._common import TREE_LEVELS, _tokenize

_GENERIC_BRANCH_STOPWORDS = frozenset(
    {"room", "area", "zone", "space", "floor", "level"}
)


def _strip_generic_branch_tokens(tokens: set[str]) -> set[str]:
    specific = tokens - _GENERIC_BRANCH_STOPWORDS
    return specific if specific else tokens


@dataclass
class TreeNode:
    """Node inside ``HierarchicalMemoryTree`` with multi-parent support."""

    node_id: str
    level: str
    label: str
    created_ns: int = 0
    parent_ids: set[str] = field(default_factory=set)
    child_ids: set[str] = field(default_factory=set)
    submap_id: str = ""
    observation_id: str = ""
    description: str = ""
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TreePruneResult:
    """Result of top-down hierarchical tree pruning."""

    leaf_ids: tuple[str, ...]
    matched_branch_ids: tuple[str, ...]
    fallback_triggered: bool
    global_leaf_count: int


class HierarchicalMemoryTree:
    """Top-down multi-parent memory tree with permanent global fallback.

    Hierarchy:
    ``building -> floor -> room -> trajectory_segment -> leaf``

    Doorways, stairs, and open-plan transition entities may attach to multiple
    parents (e.g., two rooms or two floors) so pruning either branch still
    surfaces the shared boundary leaf. When pruning produces no surviving
    leaves, ``prune_candidates`` falls back permanently to all causally valid
    leaves.
    """

    def __init__(self) -> None:
        self._nodes: dict[str, TreeNode] = {}
        self._by_level: dict[str, set[str]] = {lvl: set() for lvl in TREE_LEVELS}
        self._edge_created_ns: dict[tuple[str, str], int] = {}
        self._edge_stale_ns: dict[tuple[str, str], int] = {}

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    def add_node(
        self,
        *,
        node_id: str,
        level: str,
        label: str,
        created_ns: int = 0,
        parent_ids: Iterable[str] = (),
        submap_id: str = "",
        observation_id: str = "",
        description: str = "",
        tags: Sequence[str] = (),
        metadata: dict[str, Any] | None = None,
    ) -> TreeNode:
        if level not in self._by_level:
            raise ValueError(f"Unsupported tree level: {level!r}")
        existing = self._nodes.get(node_id)
        if existing is None:
            node = TreeNode(
                node_id=node_id,
                level=level,
                label=label,
                created_ns=int(created_ns),
                submap_id=submap_id,
                observation_id=observation_id,
                description=description,
                tags=tuple(tags),
                metadata=dict(metadata or {}),
            )
            self._nodes[node_id] = node
            self._by_level[level].add(node_id)
        else:
            node = existing
            if label and not node.label:
                node.label = label
            if description and not node.description:
                node.description = description
            if tags:
                merged_tags = list(dict.fromkeys([*node.tags, *tags]))
                node.tags = tuple(merged_tags)
            if metadata:
                node.metadata.update(metadata)
            node.created_ns = min(node.created_ns, int(created_ns))

        for pid in parent_ids:
            self.link_parent(child_id=node_id, parent_id=pid)
        return node

    def link_parent(
        self,
        *,
        child_id: str,
        parent_id: str,
        created_ns: int | None = None,
    ) -> None:
        """Links ``parent_id -> child_id`` allowing multiple parents per node."""
        if child_id == parent_id:
            raise ValueError("Self-loop parent link is not allowed in tree")
        child = self._nodes.get(child_id)
        parent = self._nodes.get(parent_id)
        if child is None or parent is None:
            raise KeyError(f"Missing node for tree link {parent_id!r} -> {child_id!r}")
        key = (parent_id, child_id)
        already_linked = parent_id in child.parent_ids
        child.parent_ids.add(parent_id)
        parent.child_ids.add(child_id)
        if created_ns is not None:
            ts_val = int(created_ns)
            if not already_linked:
                self._edge_created_ns[key] = ts_val
            elif key in self._edge_created_ns:
                self._edge_created_ns[key] = min(self._edge_created_ns[key], ts_val)

    def mark_link_stale(
        self,
        *,
        parent_id: str,
        child_id: str,
        stale_since_ns: int,
    ) -> None:
        """Marks a prior-created parent link stale from ``stale_since_ns`` onward."""
        key = (parent_id, child_id)
        prev = self._edge_stale_ns.get(key)
        ts_val = int(stale_since_ns)
        self._edge_stale_ns[key] = ts_val if prev is None else min(prev, ts_val)

    def _is_link_valid_at(
        self, parent_id: str, child_id: str, as_of_ns: int | None
    ) -> bool:
        key = (parent_id, child_id)
        created = self._edge_created_ns.get(key)
        stale_ns = self._edge_stale_ns.get(key)
        if as_of_ns is None:
            return stale_ns is None
        t = int(as_of_ns)
        if created is not None and created > t:
            return False
        if stale_ns is not None and t >= stale_ns:
            return False
        return True

    def parents_of(self, node_id: str) -> tuple[str, ...]:
        node = self._nodes.get(node_id)
        if node is None:
            return ()
        return tuple(sorted(node.parent_ids))

    def _collect_descendant_leaves(
        self, start_ids: Iterable[str], *, as_of_ns: int | None
    ) -> set[str]:
        leaves: set[str] = set()
        queue = deque(start_ids)
        visited: set[str] = set()
        while queue:
            nid = queue.popleft()
            if nid in visited:
                continue
            visited.add(nid)
            node = self._nodes.get(nid)
            if node is None:
                continue
            if as_of_ns is not None and node.created_ns > int(as_of_ns):
                continue
            if node.level == "leaf":
                leaves.add(nid)
            else:
                for cid in node.child_ids:
                    if cid not in visited and self._is_link_valid_at(nid, cid, as_of_ns):
                        queue.append(cid)
        return leaves

    def all_leaves(self, *, as_of_ns: int | None = None) -> tuple[str, ...]:
        leaves = [
            nid
            for nid in self._by_level["leaf"]
            if as_of_ns is None or self._nodes[nid].created_ns <= int(as_of_ns)
        ]
        leaves.sort()
        return tuple(leaves)

    def _branch_match_score(
        self,
        node: TreeNode,
        query_tokens: set[str],
        region_hints: set[str],
    ) -> float:
        text_pool = " ".join([node.label, node.description, *node.tags]).strip()
        node_tokens = _strip_generic_branch_tokens(_tokenize(text_pool))
        score = 0.0
        if region_hints:
            eff_hints = _strip_generic_branch_tokens(region_hints)
            overlap = eff_hints.intersection(node_tokens)
            if overlap:
                score += float(len(overlap)) / float(max(1, len(eff_hints)))
        if query_tokens:
            eff_query = _strip_generic_branch_tokens(query_tokens)
            overlap_q = eff_query.intersection(node_tokens)
            if overlap_q:
                score += 0.5 * float(len(overlap_q)) / float(max(1, len(eff_query)))
        return score

    def prune_candidates(
        self,
        query_text: str,
        *,
        region_hints: Sequence[str] = (),
        floor_hints: Sequence[str] = (),
        as_of_ns: int | None = None,
        min_branch_score: float = 0.15,
    ) -> TreePruneResult:
        """Top-down branch pruning with multi-parent preservation and global fallback."""
        global_leaves = self.all_leaves(as_of_ns=as_of_ns)
        if not global_leaves:
            return TreePruneResult(
                leaf_ids=(),
                matched_branch_ids=(),
                fallback_triggered=False,
                global_leaf_count=0,
            )

        q_tokens = _tokenize(query_text)
        r_hints = set()
        for hint in region_hints:
            r_hints.update(_tokenize(hint))
        f_hints = set()
        for hint in floor_hints:
            f_hints.update(_tokenize(hint))

        # Top-down pass: building -> floor -> room -> trajectory_segment
        active_branches: list[str] = [
            nid
            for nid in self._by_level["building"]
            if as_of_ns is None or self._nodes[nid].created_ns <= int(as_of_ns)
        ]

        # Narrow at floor level if floor_hints are supplied.
        if f_hints:
            matched_floors: list[str] = []
            for fid in self._by_level["floor"]:
                fnode = self._nodes[fid]
                if as_of_ns is not None and fnode.created_ns > int(as_of_ns):
                    continue
                if self._branch_match_score(fnode, q_tokens, f_hints) >= min_branch_score:
                    matched_floors.append(fid)
            if matched_floors:
                active_branches = matched_floors
            else:
                return TreePruneResult(
                    leaf_ids=global_leaves,
                    matched_branch_ids=(),
                    fallback_triggered=True,
                    global_leaf_count=len(global_leaves),
                )

        # Narrow at room / trajectory_segment level using region hints or query tokens.
        matched_mid: list[str] = []
        candidate_mid_ids: set[str] = set()
        if f_hints and active_branches:
            # Descend only from matched floors.
            q_bfs = deque(active_branches)
            seen_bfs: set[str] = set()
            while q_bfs:
                nid = q_bfs.popleft()
                if nid in seen_bfs:
                    continue
                seen_bfs.add(nid)
                node = self._nodes[nid]
                if node.level in ("room", "trajectory_segment"):
                    candidate_mid_ids.add(nid)
                for cid in node.child_ids:
                    cnode = self._nodes.get(cid)
                    if (
                        cnode is not None
                        and self._is_link_valid_at(nid, cid, as_of_ns)
                        and (as_of_ns is None or cnode.created_ns <= int(as_of_ns))
                    ):
                        q_bfs.append(cid)
        else:
            candidate_mid_ids = {
                nid
                for lvl in ("room", "trajectory_segment")
                for nid in self._by_level[lvl]
                if as_of_ns is None or self._nodes[nid].created_ns <= int(as_of_ns)
            }

        search_hints = r_hints if r_hints else q_tokens
        if search_hints:
            for mid_id in sorted(candidate_mid_ids):
                mnode = self._nodes[mid_id]
                if self._branch_match_score(mnode, q_tokens, search_hints) >= min_branch_score:
                    matched_mid.append(mid_id)

        if matched_mid:
            leaves = self._collect_descendant_leaves(matched_mid, as_of_ns=as_of_ns)
            if leaves:
                return TreePruneResult(
                    leaf_ids=tuple(sorted(leaves)),
                    matched_branch_ids=tuple(sorted(matched_mid)),
                    fallback_triggered=False,
                    global_leaf_count=len(global_leaves),
                )
        elif f_hints and active_branches and not r_hints:
            # Floor-only query matched a floor branch without narrower room hints.
            leaves = self._collect_descendant_leaves(active_branches, as_of_ns=as_of_ns)
            if leaves:
                return TreePruneResult(
                    leaf_ids=tuple(sorted(leaves)),
                    matched_branch_ids=tuple(sorted(active_branches)),
                    fallback_triggered=False,
                    global_leaf_count=len(global_leaves),
                )

        # Permanent fallback: never return empty when global memory has leaves.
        return TreePruneResult(
            leaf_ids=global_leaves,
            matched_branch_ids=(),
            fallback_triggered=True,
            global_leaf_count=len(global_leaves),
        )
