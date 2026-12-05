"""支持多父节点与全局回退的层次化记忆树。"""

from __future__ import annotations

import math
from functools import lru_cache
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
    """``HierarchicalMemoryTree`` 中支持多父节点的树节点。"""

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
    """自顶向下层次化树剪枝的结果。"""

    leaf_ids: tuple[str, ...]
    matched_branch_ids: tuple[str, ...]
    fallback_triggered: bool
    global_leaf_count: int
    leaf_evidence: dict[str, tuple[int, int]] = field(default_factory=dict)
    leaf_membership: dict[str, float] = field(default_factory=dict)


class HierarchicalMemoryTree:
    """支持多父节点与永久全局回退的自顶向下记忆树。

    层级结构：
    ``building -> floor -> room -> trajectory_segment -> leaf``

    门口、楼梯与开放式过渡区域等实体可挂载到多个父节点（例如两个房间或
    两个楼层），从而在剪枝任一分支时仍能保留共享边界叶节点。当剪枝结果
    没有任何存活叶节点时，``prune_candidates`` 会永久回退到全部因果有效叶节点。
    """

    def __init__(self) -> None:
        self._nodes: dict[str, TreeNode] = {}
        self._by_level: dict[str, set[str]] = {lvl: set() for lvl in TREE_LEVELS}
        self._edge_created_ns: dict[tuple[str, str], int] = {}
        self._text_history: dict[str, dict[str, dict[tuple[int, int], set[str]]]] = {}
        self._withdrawals: set[tuple[int, int]] = set()
        self._source_stale: dict[str, set[tuple[int, int]]] = {}
        self._links: dict[tuple[str, str], dict[str, dict[tuple[int, int], float]]] = {}
        self._revision_ordered_links: set[tuple[str, str, str]] = set()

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
        required_revision: int = 0,
        source_id: str = "",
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

        evidence = (int(created_ns), int(required_revision))
        tokens = _tokenize(" ".join((label, description, *tags)))
        history = self._text_history.setdefault(node_id, {}).setdefault(source_id, {})
        history.setdefault(evidence, set()).update(tokens)
        for pid in parent_ids:
            self.link_parent(child_id=node_id, parent_id=pid, created_ns=created_ns,
                             required_revision=required_revision, source_id=source_id)
        return node

    def link_parent(
        self,
        *,
        child_id: str,
        parent_id: str,
        created_ns: int | None = None,
        required_revision: int = 0,
        source_id: str = "",
        weight: float = 1.0,
        revision_ordered: bool = False,
    ) -> None:
        """建立 ``parent_id -> child_id`` 链接，允许同一节点拥有多个父节点。"""
        if child_id == parent_id:
            raise ValueError("Self-loop parent link is not allowed in tree")
        child = self._nodes.get(child_id)
        parent = self._nodes.get(parent_id)
        if child is None or parent is None:
            raise KeyError(f"Missing node for tree link {parent_id!r} -> {child_id!r}")
        key = (parent_id, child_id)
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Parent support must have a finite positive weight")
        if parent_id not in child.parent_ids and child.child_ids:
            ancestors = [parent_id]
            visited = set()
            while ancestors:
                ancestor = ancestors.pop()
                if ancestor == child_id:
                    raise ValueError("Parent link would introduce a cycle in the tree")
                if ancestor not in visited:
                    visited.add(ancestor)
                    ancestors.extend(self._nodes[ancestor].parent_ids)
        child.parent_ids.add(parent_id)
        parent.child_ids.add(child_id)
        ts = int(created_ns) if created_ns is not None else max(child.created_ns, parent.created_ns)
        self._edge_created_ns[key] = min(self._edge_created_ns.get(key, ts), ts)
        history = self._links.setdefault(key, {}).setdefault(source_id, {})
        history[(ts, int(required_revision))] = float(weight)
        if revision_ordered:
            self._revision_ordered_links.add((parent_id, child_id, source_id))

    def mark_link_stale(
        self, *, parent_id: str, child_id: str, stale_since_ns: int,
        required_revision: int = 0, source_id: str = "",
    ) -> None:
        history = self._links.setdefault((parent_id, child_id), {}).setdefault(source_id, {})
        key = (int(stale_since_ns), int(required_revision))
        history[key] = 0.0
        self._withdrawals.add(key)

    def mark_source_stale(self, source_id: str, *, stale_since_ns: int,
                          required_revision: int = 0) -> None:
        """仅撤回该来源先前的文本与归属关系断言。"""
        if not source_id:
            raise ValueError("A named source is required for a source retraction")
        key = (int(stale_since_ns), int(required_revision))
        self._source_stale.setdefault(source_id, set()).add(key)
        self._withdrawals.add(key)

    def _source_cutoff(self, source, as_of_ns, pose_revision):
        return max((key for key in self._source_stale.get(source, ())
                    if _visible(key, as_of_ns, pose_revision)), default=None)

    def _visible_text(self, nid, as_of_ns, pose_revision):
        for source, history in self._text_history[nid].items():
            cutoff = self._source_cutoff(source, as_of_ns, pose_revision)
            for key, words in history.items():
                if _visible(key, as_of_ns, pose_revision) and (cutoff is None or key > cutoff):
                    yield key, words

    def parents_of(self, node_id: str) -> tuple[str, ...]:
        node = self._nodes.get(node_id)
        if node is None:
            return ()
        return tuple(sorted(node.parent_ids))

    def all_leaves(self, *, as_of_ns: int | None = None,
                   pose_revision: int | None = None) -> tuple[str, ...]:
        return tuple(sorted(nid for nid in self._by_level["leaf"]
                            if next(self._visible_text(nid, as_of_ns, pose_revision), None)))

    def prune_candidates(
        self, query_text: str, *, region_hints: Sequence[str] = (),
        floor_hints: Sequence[str] = (), as_of_ns: int | None = None,
        pose_revision: int | None = None, min_branch_score: float = 0.15,
    ) -> TreePruneResult:
        """汇总可见的父节点支持度，并保留每次决策的因果证据边界。"""
        leaves = self.all_leaves(as_of_ns=as_of_ns, pose_revision=pose_revision)
        if not leaves:
            return TreePruneResult((), (), False, 0)

        def visible(key):
            return _visible(key, as_of_ns, pose_revision)

        def global_fallback():
            cutoff = withdrawn_selection() if self._withdrawals else (0, 0)
            evidence = {
                nid: _upper((cutoff, min(key for key, _ in
                                        self._visible_text(nid, as_of_ns, pose_revision))))
                for nid in leaves
            }
            return TreePruneResult(leaves, (), True, len(leaves), evidence)

        q_tokens = _strip_generic_branch_tokens(_tokenize(query_text))
        floor = _strip_generic_branch_tokens(_tokenize(" ".join(floor_hints)))
        region = _strip_generic_branch_tokens(_tokenize(" ".join(region_hints)))

        def live_text(nid):
            return self._visible_text(nid, as_of_ns, pose_revision)

        def matches(levels, hints, text=live_text):
            result = {}
            for level in levels:
                for nid in self._by_level[level]:
                    words = {}
                    for key, tokens in text(nid):
                        for token in tokens:
                            words[token] = min(words.get(token, key), key)
                    specific = _strip_generic_branch_tokens(set(words))
                    hint_hits = hints & specific
                    query_hits = q_tokens & specific
                    score = len(hint_hits) / max(1, len(hints))
                    score += 0.5 * len(query_hits) / max(1, len(q_tokens))
                    if (hint_hits or query_hits) and score >= min_branch_score:
                        result[nid] = _upper(words[t] for t in hint_hits | query_hits)
            return result

        @lru_cache(None)
        def parents(nid):
            weights = {}
            evidence = []
            for pid in sorted(self._nodes[nid].parent_ids):
                creations = [key for key, _ in self._visible_text(pid, as_of_ns, pose_revision)]
                if not creations:
                    for source in self._text_history[pid]:
                        cutoff = self._source_cutoff(source, as_of_ns, pose_revision)
                        if cutoff is not None:
                            evidence.append(cutoff)
                    continue
                sources = self._links[(pid, nid)]
                support = 0.0
                for source, history in sources.items():
                    is_rev_ord = (pid, nid, source) in self._revision_ordered_links
                    ord_fn = (lambda k: (k[1], k[0])) if is_rev_ord else (lambda k: k)
                    key = max(
                        (k for k in history if visible(k)),
                        key=ord_fn,
                        default=None,
                    )
                    if key is None:
                        continue
                    cutoff = self._source_cutoff(source, as_of_ns, pose_revision)
                    if cutoff is not None and key <= cutoff:
                        evidence.append(cutoff)
                        continue
                    weight = history[key]
                    # 连续不断的支持度重放不会刷新其最早来源凭证。
                    earlier = sorted(
                        (k for k in history if ord_fn(k) < ord_fn(key) and visible(k)),
                        key=ord_fn,
                    )
                    for k in reversed(earlier):
                        if history[k] != weight or (cutoff is not None and k <= cutoff):
                            break
                        key = k
                    evidence.append(key)
                    support = max(support, weight)
                if support:
                    weights[pid] = support
                    evidence.append(min(creations))
            total = sum(weights.values())
            return [(pid, w / total) for pid, w in weights.items()], _upper(evidence)

        def descend(roots):
            @lru_cache(None)
            def membership(nid):
                if nid in roots:
                    return roots[nid]
                parent_weights, edge_key = parents(nid)
                score = 0.0
                deps = [edge_key]
                for pid, fraction in parent_weights:
                    parent_score, parent_key = membership(pid)
                    if parent_score:
                        score += fraction * parent_score
                        deps.append(parent_key)
                return score, _upper(deps)
            return membership

        def withdrawn_selection():
            """仅在曾受支持的匹配路径上查找撤回时间。"""
            live = (0, 0)

            def alternatives(keys):
                keys = list(keys)
                if not keys:
                    return None  # 该前缀内不存在支持断言。
                return live if live in keys else _upper(keys)

            def withdrawn_after(source, key):
                return min((k for k in self._source_stale.get(source, ())
                            if k >= key and visible(k)), default=live)

            @lru_cache(None)
            def historical_text(nid):
                tokens = {}
                assertions = []
                for source, history in self._text_history[nid].items():
                    for key, words in history.items():
                        if visible(key):
                            cutoff = withdrawn_after(source, key)
                            assertions.append(cutoff)
                            for word in words:
                                tokens.setdefault(word, []).append(cutoff)
                return ([(alternatives(keys), (word,)) for word, keys in tokens.items()],
                        alternatives(assertions))

            @lru_cache(None)
            def link_cutoff(parent, child):
                cutoffs = []
                for source, history in self._links[parent, child].items():
                    is_rev_ord = (parent, child, source) in self._revision_ordered_links
                    ord_fn = (lambda k: (k[1], k[0])) if is_rev_ord else (lambda k: k)
                    positives = [k for k, w in history.items() if w > 0 and visible(k)]
                    if positives:
                        last = max(positives, key=ord_fn)
                        closed = [
                            k
                            for k, w in history.items()
                            if w == 0 and ord_fn(k) >= ord_fn(last) and visible(k)
                        ]
                        source_end = withdrawn_after(source, last)
                        if source_end != live:
                            closed.append(source_end)
                        cutoffs.append(min(closed, default=live))
                return alternatives(cutoffs)

            def paths(roots):
                @lru_cache(None)
                def visit(nid):
                    if nid in roots:
                        return roots[nid]
                    existence = historical_text(nid)[1]
                    if existence is None:
                        return None
                    ends = []
                    for parent in self._nodes[nid].parent_ids:
                        upstream = visit(parent)
                        if upstream is not None:
                            edge = link_cutoff(parent, nid)
                            if edge is not None:
                                ends.append(_upper((upstream, edge, existence)))
                    return alternatives(ends)
                return visit

            def words(nid):
                return historical_text(nid)[0]

            floor_roots = matches(("floor",), floor, words) if floor else {}
            from_floor = paths(floor_roots)
            middle = matches(("room", "trajectory_segment"), region or q_tokens, words)
            roots = {}
            for nid, end in middle.items():
                floor_end = from_floor(nid) if floor else live
                if floor_end is not None:
                    roots[nid] = _upper((end, floor_end))
            if not roots and floor and not region:
                roots = floor_roots
            if not roots:
                return live
            from_root = paths(roots)
            return _upper(end for nid in self._by_level["leaf"]
                          if (end := from_root(nid)) is not None)

        floors = matches(("floor",), floor) if floor else {}
        if floor and not floors:
            return global_fallback()
        roots = {nid: (1.0, key) for nid, key in floors.items()}
        in_floor = descend(roots)
        middle = matches(("room", "trajectory_segment"), region or q_tokens)
        room_roots = {}
        for nid, key in middle.items():
            fraction, floor_key = in_floor(nid) if floor else (1.0, (0, 0))
            if fraction:
                room_roots[nid] = fraction, _upper((key, floor_key))
        if room_roots:
            roots = room_roots
        elif region or not floor:
            return global_fallback()
        membership = descend(roots)
        weights = {}
        provenance = {}
        for nid in leaves:
            weight, key = membership(nid)
            if weight:
                weights[nid] = weight
                creation = min(k for k, _ in self._visible_text(nid, as_of_ns, pose_revision))
                provenance[nid] = _upper((creation, key))
        if not weights:
            return global_fallback()
        return TreePruneResult(tuple(weights), tuple(sorted(roots)), False, len(leaves),
                               provenance, weights)


def _visible(key, as_of_ns, pose_revision):
    return ((as_of_ns is None or key[0] <= as_of_ns)
            and (pose_revision is None or key[1] <= pose_revision))


def _upper(keys):
    stamp = revision = 0
    for ts, rev in keys:
        stamp = max(stamp, ts)
        revision = max(revision, rev)
    return stamp, revision
