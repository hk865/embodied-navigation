"""L0-L3 hierarchical submap memory, failure ledger, and STOP verification.

Wraps :class:`KeyframeSceneGraph` with:
- Monotonic ``map_revision`` versioning and staleness tracking across loop updates.
- Four-tier retrieval pyramid (L0 global topology <1 KB -> L1 room/submap summaries
  -> L2 object instances & failure ledger -> L3 on-demand keyframe RGB references).
- In-episode ``Attempt & Failure Ledger`` geographic blacklist to stop repeat loops.
- Pre-STOP geometric & evidence verification to separate Oracle Stop from active STOP.
"""

from __future__ import annotations

from .store import HierarchicalMemoryStore
from .types import (
    FAILURE_OUTCOMES,
    GEOGRAPHIC_FAILURE_ACTIONS,
    GEOGRAPHIC_FAILURE_OUTCOMES,
    MEMORY_SCHEMA,
    NON_GEO_REJECTION_REASONS,
    SUPPORT_SURFACE_KEYWORDS,
    AttemptRecord,
    KeyframeRichMeta,
    ObjectEvidenceMeta,
    StopVerificationResult,
    ZoneCoverageMeta,
    _cosine_similarity,
    _finite_xyz,
    _is_contiguous_token_subsequence,
    _label_match_score,
    _label_strict_match,
    _normalize_embedding,
    _tokenize,
    _tokenize_list,
    _xy_dist,
    label_match_score,
    label_strict_match,
    tokenize,
    tokenize_list,
)

__all__ = [
    "FAILURE_OUTCOMES",
    "GEOGRAPHIC_FAILURE_ACTIONS",
    "GEOGRAPHIC_FAILURE_OUTCOMES",
    "MEMORY_SCHEMA",
    "NON_GEO_REJECTION_REASONS",
    "SUPPORT_SURFACE_KEYWORDS",
    "AttemptRecord",
    "HierarchicalMemoryStore",
    "KeyframeRichMeta",
    "ObjectEvidenceMeta",
    "StopVerificationResult",
    "ZoneCoverageMeta",
    "_cosine_similarity",
    "_finite_xyz",
    "_is_contiguous_token_subsequence",
    "_label_match_score",
    "_label_strict_match",
    "_normalize_embedding",
    "_tokenize",
    "_tokenize_list",
    "_xy_dist",
    "label_match_score",
    "label_strict_match",
    "tokenize",
    "tokenize_list",
]
