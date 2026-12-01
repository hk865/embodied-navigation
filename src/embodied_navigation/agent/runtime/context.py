"""Prefix-stable multi-turn context manager with lazy 200K compaction for KV-cache efficiency."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

from embodied_navigation.agent.runtime.types import (
    AssistantTurn,
    ImageAttachment,
    ToolCall,
    ToolResult,
    TurnUsage,
)
from embodied_navigation.common.llm_config import encode_image_part as _encode_image_part


_OMITTED_IMAGE_PLACEHOLDER = "[historical image omitted during context compaction]"

_DS_PATCH_SIZE = 14
_DS_DOWNSAMPLE_RATIO = 3
_DS_MAX_IMAGE_TOKENS = 1024
_DS_MIN_PIXELS = 544 * 544
_DS_CELL_SIZE = _DS_PATCH_SIZE * _DS_DOWNSAMPLE_RATIO
_DS_FALLBACK_IMAGE_TOKENS = 652


def deepseek_image_tokens(width: int, height: int) -> int:
    """Exact port of DeepSeek vision-token calculator (PATCH=14, RATIO=3, MIN=544^2, MAX=1024)."""
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        return _DS_FALLBACK_IMAGE_TOKENS

    def _ceil_div(val: int, div: int) -> int:
        return (val + div - 1) // div

    def _grid_tokens(gh: int, gw: int) -> int:
        return gh * (gw + 1) + 2

    def _grid_cells(padded_len: int) -> int:
        return _ceil_div(padded_len // _DS_PATCH_SIZE, _DS_DOWNSAMPLE_RATIO)

    def _solve_resize_ratio(cur_h: int, cur_w: int, budget: int) -> tuple[int, int, int, int, int]:
        aspect = cur_h / cur_w
        ideal_gw = math.sqrt((budget - 2) / aspect + 0.25) - 0.5
        ideal_gh = ideal_gw * aspect
        if ideal_gw < 1.0:
            solved_gw = 1
            solved_gh = (budget - 2) // (solved_gw + 1)
            best_w = solved_gw * _DS_CELL_SIZE
            best_h = solved_gh * _DS_CELL_SIZE
        elif ideal_gh < 1.0:
            solved_gh = 1
            solved_gw = (budget - 2) // solved_gh - 1
            best_w = solved_gw * _DS_CELL_SIZE
            best_h = solved_gh * _DS_CELL_SIZE
        else:
            solved_gw = int(ideal_gw)
            solved_gh = int(ideal_gh)
            scale = min(
                (solved_gw * _DS_CELL_SIZE) / cur_w,
                (solved_gh * _DS_CELL_SIZE) / cur_h,
            )
            best_w = int((cur_w * scale) / _DS_PATCH_SIZE) * _DS_PATCH_SIZE
            best_h = int((cur_h * scale) / _DS_PATCH_SIZE) * _DS_PATCH_SIZE
        gh = _grid_cells(best_h)
        gw = _grid_cells(best_w)
        return (gh, gw, best_h, best_w, _grid_tokens(gh, gw))

    def _resize_once(cur_w: int, cur_h: int) -> tuple[int, int, int, int, int]:
        sw = cur_w
        sh = cur_h
        pixels = sw * sh
        if 0 < pixels < _DS_MIN_PIXELS:
            scale = math.sqrt(_DS_MIN_PIXELS / pixels)
            sw = int(sw * scale)
            sh = int(sh * scale)
        pw = _ceil_div(sw, _DS_PATCH_SIZE) * _DS_PATCH_SIZE
        ph = _ceil_div(sh, _DS_PATCH_SIZE) * _DS_PATCH_SIZE
        gh = _grid_cells(ph)
        gw = _grid_cells(pw)
        num = _grid_tokens(gh, gw)
        if num <= _DS_MAX_IMAGE_TOKENS:
            return (gh, gw, ph, pw, num)
        return _solve_resize_ratio(sh, sw, _DS_MAX_IMAGE_TOKENS)

    res = _resize_once(w, h)
    for _ in range(9):
        nxt = _resize_once(res[3], res[2])
        if nxt == res:
            return res[4]
        res = nxt
    return min(_DS_MAX_IMAGE_TOKENS, res[4])


def _image_size_from_url(url: str) -> tuple[int, int] | None:
    """Read image dimensions after transport compression and resizing."""
    if not url.startswith("data:") or ";base64," not in url:
        return None
    try:
        from PIL import Image

        b64 = url.split(";base64,", 1)[1]
        raw = base64.b64decode(b64, validate=False)
        with Image.open(io.BytesIO(raw)) as im:
            w, h = im.size
        return w, h
    except Exception:
        return None


def _image_tokens_from_url(url: str) -> int:
    size = _image_size_from_url(url)
    return deepseek_image_tokens(*size) if size else _DS_FALLBACK_IMAGE_TOKENS


def _url_digest(url: str) -> str:
    return hashlib.sha1(url.encode("ascii", errors="ignore")).hexdigest()


def _estimate_message_metrics(
    msg: dict[str, Any],
    *,
    image_url_tokens: Mapping[str, int] | None = None,
) -> tuple[int, int, int]:
    """Return conservative ``(token_estimate, image_count, payload_bytes_est)`` for one message."""
    chars = 0
    imgs = 0
    img_tokens = 0
    payload_bytes = 32
    content = msg.get("content")
    if isinstance(content, str):
        chars += len(content)
        payload_bytes += len(content.encode("utf-8", errors="replace"))
    elif isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "image_url":
                imgs += 1
                img_obj = part.get("image_url")
                url = str(img_obj.get("url", "")) if isinstance(img_obj, dict) else ""
                payload_bytes += len(url) + 48
                if image_url_tokens is not None and url:
                    img_tokens += int(
                        image_url_tokens.get(_url_digest(url), _DS_FALLBACK_IMAGE_TOKENS)
                    )
                elif image_url_tokens is not None:
                    img_tokens += _DS_FALLBACK_IMAGE_TOKENS
                else:
                    img_tokens += 320
            elif part.get("type") == "text":
                t_str = str(part.get("text", ""))
                chars += len(t_str)
                payload_bytes += len(t_str.encode("utf-8", errors="replace")) + 24
    reas = msg.get("reasoning_content")
    if isinstance(reas, str):
        chars += len(reas)
        payload_bytes += len(reas.encode("utf-8", errors="replace")) + 24
    tcs = msg.get("tool_calls")
    if isinstance(tcs, list):
        tc_json = json.dumps(tcs, ensure_ascii=False, separators=(",", ":"))
        chars += len(tc_json)
        payload_bytes += len(tc_json.encode("utf-8", errors="replace")) + 24
    return (max(1, chars // 3) + img_tokens, imgs, payload_bytes)


def _estimate_message_tokens(
    msg: dict[str, Any],
    *,
    image_url_tokens: Mapping[str, int] | None = None,
) -> tuple[int, int]:
    tok, imgs, _ = _estimate_message_metrics(msg, image_url_tokens=image_url_tokens)
    return tok, imgs


class PrefixStableContextManager:
    """Maintains an append-only multi-turn message list inside a 200K token budget.

    Layout between compactions (strictly immutable prefix for server KV-cache hits):
      1. ``_system_msg`` (FROZEN system prompt)
      2. ``_initial_user_msg`` (FROZEN initial goal prompt)
      3. ``_milestone_msg`` (optional, set ONLY when lazy compaction fires)
      4. ``_turn_groups`` (atomic append-only groups; never mutated after emission)

    Tool-call atomicity invariant: an ``assistant`` message carrying ``tool_calls``
    and all its corresponding ``tool`` response messages (plus any trailing ``user``
    multimodal observation) reside inside the SAME group element so compaction never
    orphans tool results from their tool call IDs.
    """

    def __init__(
        self,
        *,
        system_prompt: str,
        initial_task_prompt: str,
        allowed_image_roots: Iterable[str | Path] | None = None,
        max_context_tokens: int = 200_000,
        soft_compaction_tokens: int = 155_000,
        keep_recent_groups: int = 4,
        max_active_images: int | None = None,
        max_payload_bytes: int | None = None,
        image_offload_batch: int = 20,
        image_compress_max_bytes: int | None = None,
        image_jpeg_quality: int = 85,
    ) -> None:
        self.allowed_image_roots = (
            tuple(Path(r) for r in allowed_image_roots)
            if allowed_image_roots is not None
            else None
        )
        self.max_context_tokens = max(8192, int(max_context_tokens))
        self.soft_compaction_tokens = max(
            4096, min(self.max_context_tokens - 2048, int(soft_compaction_tokens))
        )
        self.keep_recent_groups = max(1, int(keep_recent_groups))
        self.max_active_images = (
            max(1, int(max_active_images)) if max_active_images is not None else None
        )
        self.max_payload_bytes = (
            max(4096, int(max_payload_bytes)) if max_payload_bytes is not None else None
        )
        self.image_offload_batch = max(1, int(image_offload_batch))
        self.image_compress_max_bytes = (
            max(8192, int(image_compress_max_bytes))
            if image_compress_max_bytes is not None
            else None
        )
        self.image_jpeg_quality = max(40, min(95, int(image_jpeg_quality)))

        self._system_msg: dict[str, Any] = {
            "role": "system",
            "content": str(system_prompt),
        }
        self._initial_user_msg: dict[str, Any] = {
            "role": "user",
            "content": str(initial_task_prompt),
        }
        self._milestone_msg: dict[str, Any] | None = None
        self._turn_groups: list[list[dict[str, Any]]] = []
        # Out-of-band vision-token cache (never serialized onto OpenAI JSON payloads)
        self._image_url_tokens: dict[str, int] = {}
        self._pending_frame_receipts = {}
        self._has_active_ref_override: bool = False
        self._active_ref_urls: set[str] = set()
        self._active_ref_items: list[tuple[str, dict[str, Any]]] = []

        # Telemetry metrics
        self.last_prompt_tokens: int = 0
        self._last_measured_group_count: int = 0
        self.max_prompt_tokens_seen: int = 0
        self.total_prompt_tokens: int = 0
        self.total_cached_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_reasoning_tokens: int = 0
        self.compaction_count: int = 0
        self.image_offload_count: int = 0
        self.rejected_images: list[dict[str, str]] = []

    def _cache_part_image_tokens(self, part: Mapping[str, Any], size: tuple[int, int] | None = None) -> str:
        img_obj = part.get("image_url")
        url = str(img_obj.get("url", "")) if isinstance(img_obj, Mapping) else ""
        if url:
            digest = _url_digest(url)
            if digest not in self._image_url_tokens:
                self._image_url_tokens[digest] = deepseek_image_tokens(*size) if size else _image_tokens_from_url(url)
        return url

    def set_active_reference_images(self, images: Sequence[ImageAttachment]) -> None:
        """Register the current subtask's active reference images and unpin prior subtasks' refs."""
        self._has_active_ref_override = True
        self._active_ref_urls.clear()
        self._active_ref_items.clear()
        for att in images:
            try:
                resolved = Path(att.path).resolve()
            except (OSError, ValueError):
                continue
            part = _encode_image_part(
                resolved,
                allowed_roots=self.allowed_image_roots,
                compress_max_bytes=self.image_compress_max_bytes,
                jpeg_quality=self.image_jpeg_quality,
            )
            if part is None:
                continue
            url = self._cache_part_image_tokens(part)
            lbl = att.label.strip() if att.label else resolved.name
            if url:
                self._active_ref_urls.add(url)
            self._active_ref_items.append((lbl, part))

        # Immediately unpin/strip any stale prior-subtask reference image still embedded in _milestone_msg
        if self._milestone_msg is not None and isinstance(self._milestone_msg.get("content"), list):
            new_blocks: list[dict[str, Any]] = []
            for blk in self._milestone_msg["content"]:
                if isinstance(blk, dict) and blk.get("type") == "image_url":
                    blk_url = str((blk.get("image_url") or {}).get("url", ""))
                    if blk_url not in self._active_ref_urls:
                        new_blocks.append({"type": "text", "text": _OMITTED_IMAGE_PLACEHOLDER})
                        continue
                new_blocks.append(blk)
            self._milestone_msg["content"] = new_blocks

    def _build_user_multimodal_msg(
        self,
        text: str,
        images: Sequence[ImageAttachment] = (),
    ) -> dict[str, Any]:
        if not images:
            return {"role": "user", "content": text}

        seen_paths: set[Path] = set()
        img_labels: list[str] = []
        img_parts: list[dict[str, Any]] = []
        for idx, att in enumerate(images, start=1):
            try:
                resolved = Path(att.path).resolve()
            except (OSError, ValueError):
                self.rejected_images.append(
                    {"path": str(att.path), "reason": "resolve_error"}
                )
                continue
            if resolved in seen_paths:
                continue
            part = _encode_image_part(
                resolved,
                allowed_roots=self.allowed_image_roots,
                compress_max_bytes=self.image_compress_max_bytes,
                jpeg_quality=self.image_jpeg_quality,
            )
            if part is None:
                self.rejected_images.append(
                    {"path": str(att.path), "reason": "rejected_by_guard"}
                )
                continue
            lbl = att.label.strip() if att.label else resolved.name
            if att.on_encoded is not None:
                sent_size = _image_size_from_url(part["image_url"]["url"])
                if sent_size is None:
                    continue
                frame_label, delivered = att.on_encoded(*sent_size)
                lbl += " " + frame_label
                self._pending_frame_receipts[id(part)] = (part, delivered)
            else:
                sent_size = None
            self._cache_part_image_tokens(part, sent_size)
            seen_paths.add(resolved)
            img_labels.append(f"Image {len(img_parts) + 1}: {lbl}")
            img_parts.append(part)

        if not img_parts:
            return {"role": "user", "content": text}
        header = f"[ATTACHED_IMAGES: {'; '.join(img_labels)}]\n"
        return {
            "role": "user",
            "content": [{"type": "text", "text": header + text}, *img_parts],
        }

    def append_observation_turn(
        self,
        text: str,
        *,
        images: Sequence[ImageAttachment] = (),
    ) -> None:
        """Append a fresh user observation group without modifying prior prefix."""
        msg = self._build_user_multimodal_msg(text, images)
        self._turn_groups.append([msg])

    def append_subtask_transition(
        self,
        subtask_prompt: str,
        *,
        initial_images: Sequence[ImageAttachment] = (),
        state_text: str = "",
    ) -> None:
        """Append a sequential subtask switch into the live conversation preserving KV-cache."""
        parts = [p for p in (subtask_prompt.strip(), state_text.strip()) if p]
        self.append_observation_turn("\n".join(parts), images=initial_images)

    def append_tool_exchange(
        self,
        turn: AssistantTurn,
        tool_results: Sequence[ToolResult],
        *,
        followup_text: str = "",
        followup_images: Sequence[ImageAttachment] = (),
    ) -> None:
        """Atomically append assistant tool calls, serialized tool outputs, and new images.

        Note: OpenAI/OpenCode multimodal gateways expect ``image_url`` blocks inside
        ``role="user"`` messages rather than ``role="tool"``; therefore ``role="tool"``
        always carries compact JSON text, and any newly rendered RGB/floorplan images
        are attached in a trailing ``role="user"`` message within the same atomic group.
        """
        group: list[dict[str, Any]] = []
        asst_msg: dict[str, Any] = {
            "role": "assistant",
            "content": turn.content if turn.content else "",
        }
        if turn.reasoning_content:
            asst_msg["reasoning_content"] = turn.reasoning_content
        if turn.tool_calls:
            asst_msg["tool_calls"] = [
                {
                    "id": tc.call_id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": (
                            tc.raw_arguments
                            if tc.raw_arguments
                            else json.dumps(tc.arguments, ensure_ascii=False)
                        ),
                    },
                }
                for tc in turn.tool_calls
            ]
        group.append(asst_msg)

        all_images: list[ImageAttachment] = []
        for tr in tool_results:
            group.append(
                {
                    "role": "tool",
                    "tool_call_id": tr.call_id,
                    "content": json.dumps(
                        tr.payload, ensure_ascii=False, separators=(",", ":")
                    ),
                }
            )
            if tr.images:
                all_images.extend(tr.images)

        if followup_images:
            all_images.extend(followup_images)

        if all_images or followup_text.strip():
            group.append(
                self._build_user_multimodal_msg(
                    followup_text.strip() or "[UPDATED_OBSERVATION]",
                    all_images,
                )
            )
        self._turn_groups.append(group)

    def append_nudge(self, turn: AssistantTurn, nudge_text: str) -> None:
        """Append a non-tool assistant reply followed by a compact tool-use nudge."""
        asst_msg: dict[str, Any] = {
            "role": "assistant",
            "content": turn.content if turn.content else "",
        }
        if turn.reasoning_content:
            asst_msg["reasoning_content"] = turn.reasoning_content
        self._turn_groups.append(
            [asst_msg, {"role": "user", "content": str(nudge_text)}]
        )

    @staticmethod
    def _merge_adjacent_user_messages(
        msgs: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Merge consecutive ``role='user'`` entries cleanly without altering storage."""
        merged: list[dict[str, Any]] = []
        for msg in msgs:
            if msg.get("role") == "user" and merged and merged[-1].get("role") == "user":
                prev = merged[-1]
                prev_c = prev.get("content")
                cur_c = msg.get("content")
                if isinstance(prev_c, str) and isinstance(cur_c, str):
                    merged[-1] = {"role": "user", "content": f"{prev_c}\n{cur_c}"}
                else:
                    blocks: list[dict[str, Any]] = []
                    for c in (prev_c, cur_c):
                        if isinstance(c, str) and c:
                            blocks.append({"type": "text", "text": c})
                        elif isinstance(c, list):
                            blocks.extend(c)
                    merged[-1] = {"role": "user", "content": blocks}
            else:
                merged.append(msg)
        return merged

    def build_messages(self) -> list[dict[str, Any]]:
        """Assemble full OpenAI ``messages`` array preserving exact prefix identity."""
        msgs: list[dict[str, Any]] = [self._system_msg, self._initial_user_msg]
        if self._milestone_msg is not None:
            msgs.append(self._milestone_msg)
        for grp in self._turn_groups:
            msgs.extend(grp)
        return self._merge_adjacent_user_messages(msgs)

    def acknowledge_frame_delivery(
        self, messages: list[dict[str, Any]], *, omitted: bool = False,
    ) -> None:
        """Activate only attachments retained in a successful provider request."""
        if not self._pending_frame_receipts:
            return
        pending = {}
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    receipt = self._pending_frame_receipts.pop(id(part), None)
                    if receipt is not None:
                        if omitted:
                            pending[id(part)] = receipt
                        else:
                            receipt[1]()
        self._pending_frame_receipts = pending

    def record_usage(
        self,
        usage: TurnUsage,
        *,
        route_key: str = "",
        images_stripped: bool = False,
    ) -> None:
        pt = max(0, int(usage.prompt_tokens))
        ct = max(0, int(usage.completion_tokens))
        rt = max(0, int(usage.reasoning_tokens))
        cached = max(0, int(usage.cached_tokens))
        prev_route = getattr(self, "_last_measured_route_key", "")
        if route_key and prev_route and route_key != prev_route:
            self.last_prompt_tokens = 0
        if pt > 0:
            if not images_stripped:
                self.last_prompt_tokens = pt
                self._last_measured_group_count = len(self._turn_groups)
                if route_key:
                    self._last_measured_route_key = route_key
            else:
                self.last_prompt_tokens = 0
            if pt > self.max_prompt_tokens_seen:
                self.max_prompt_tokens_seen = pt
            self.total_prompt_tokens += pt
        self.total_cached_tokens += cached
        self.total_completion_tokens += ct
        self.total_reasoning_tokens += rt

    def estimate_tokens(self) -> int:
        total = 0
        for msg in self.build_messages():
            tok, _imgs, _b = _estimate_message_metrics(
                msg, image_url_tokens=self._image_url_tokens
            )
            total += tok
        return total

    def active_image_count(self) -> int:
        return sum(_estimate_message_metrics(m)[1] for m in self.build_messages())

    def estimate_payload_bytes(self) -> int:
        return sum(_estimate_message_metrics(m)[2] for m in self.build_messages())

    def _exceeds_image_or_payload_limits(self) -> bool:
        if self.max_active_images is not None and self.active_image_count() > self.max_active_images:
            return True
        if self.max_payload_bytes is not None and self.estimate_payload_bytes() > self.max_payload_bytes:
            return True
        return False

    @staticmethod
    def _protected_image_ordinals(content: Sequence[Any]) -> set[int]:
        """Identify 1-based image ordinals pinned as TARGET_REFERENCE_IMAGE."""
        if not content or not isinstance(content[0], dict) or content[0].get("type") != "text":
            return set()
        txt = str(content[0].get("text", ""))
        m = re.search(r"\[ATTACHED_IMAGES:\s*([^\]]+)\]", txt)
        if not m:
            return set()
        pinned: set[int] = set()
        for im in re.finditer(r"Image\s+(\d+):\s*([^;\]]+)", m.group(1)):
            if "TARGET_REFERENCE_IMAGE" in im.group(2):
                pinned.add(int(im.group(1)))
        return pinned

    def _is_part_pinned(
        self,
        part: Mapping[str, Any],
        ord_idx: int,
        pinned_ordinals: set[int],
    ) -> bool:
        if self._has_active_ref_override:
            img_obj = part.get("image_url")
            url = str(img_obj.get("url", "")) if isinstance(img_obj, Mapping) else ""
            return bool(url and url in self._active_ref_urls)
        return ord_idx in pinned_ordinals

    def _has_droppable_image(self) -> bool:
        for grp in self._turn_groups:
            for msg in grp:
                content = msg.get("content")
                if not isinstance(content, list):
                    continue
                pinned = self._protected_image_ordinals(content)
                ord_idx = 0
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") == "image_url":
                        ord_idx += 1
                        if not self._is_part_pinned(part, ord_idx, pinned):
                            return True
                    elif part.get("type") == "text" and part.get("text") == _OMITTED_IMAGE_PLACEHOLDER:
                        ord_idx += 1
        return False

    def _degrade_oldest_images(self, *, min_drop: int = 0) -> int:
        """Downgrade oldest non-pinned ``image_url`` blocks using live byte/image counters."""
        dropped = 0
        rem_imgs = self.active_image_count()
        rem_bytes = self.estimate_payload_bytes()
        placeholder_txt = _OMITTED_IMAGE_PLACEHOLDER
        placeholder_bytes = len(placeholder_txt.encode("utf-8")) + 24

        def _need_more() -> bool:
            if dropped < min_drop:
                return True
            if self.max_active_images is not None and rem_imgs > self.max_active_images:
                return True
            if self.max_payload_bytes is not None and rem_bytes > self.max_payload_bytes:
                return True
            return False

        for grp in self._turn_groups:
            for msg in grp:
                content = msg.get("content")
                if not isinstance(content, list):
                    continue
                pinned = self._protected_image_ordinals(content)
                ord_idx = 0
                new_content: list[dict[str, Any]] = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        ord_idx += 1
                        if not self._is_part_pinned(part, ord_idx, pinned) and _need_more():
                            img_obj = part.get("image_url")
                            url_len = len(str(img_obj.get("url", ""))) if isinstance(img_obj, dict) else 0
                            dropped += 1
                            rem_imgs = max(0, rem_imgs - 1)
                            rem_bytes = max(0, rem_bytes - (url_len + 48) + placeholder_bytes)
                            new_content.append({"type": "text", "text": placeholder_txt})
                            continue
                    elif (
                        isinstance(part, dict)
                        and part.get("type") == "text"
                        and part.get("text") == placeholder_txt
                    ):
                        ord_idx += 1
                    new_content.append(part)
                msg["content"] = new_content
                if not _need_more():
                    return dropped
        return dropped

    def estimate_next_turn_tokens(
        self, *, tool_schema_overhead: int = 1200, completion_reserve: int = 4096
    ) -> int:
        """Estimate next request size including deltas added after last measured prompt."""
        if self.last_prompt_tokens > 0 and self._last_measured_group_count <= len(self._turn_groups):
            delta = 0
            for grp in self._turn_groups[self._last_measured_group_count :]:
                for msg in grp:
                    tok, _imgs = _estimate_message_tokens(
                        msg, image_url_tokens=self._image_url_tokens
                    )
                    delta += tok
            return self.last_prompt_tokens + delta + int(completion_reserve)
        return self.estimate_tokens() + int(tool_schema_overhead) + int(completion_reserve)

    def needs_token_compaction(self) -> bool:
        if len(self._turn_groups) <= 1:
            return False
        return self.estimate_next_turn_tokens() >= self.soft_compaction_tokens

    def needs_image_offload(self) -> bool:
        return self._exceeds_image_or_payload_limits() and self._has_droppable_image()

    def needs_compaction(self) -> bool:
        if len(self._turn_groups) <= 1:
            return self.needs_image_offload()
        if self.needs_token_compaction():
            return True
        return self._exceeds_image_or_payload_limits()

    def offload_oldest_images(self, batch_size: int | None = None) -> dict[str, Any]:
        """In-place batch offload of oldest unpinned images without dropping ``_turn_groups``."""
        target = int(batch_size) if batch_size is not None else self.image_offload_batch
        target = max(1, target)
        before_imgs = self.active_image_count()
        before_bytes = self.estimate_payload_bytes()
        before_est = self.estimate_next_turn_tokens()
        dropped = self._degrade_oldest_images(min_drop=target)
        if dropped > 0:
            self.image_offload_count += 1
            self.last_prompt_tokens = 0
            self._last_measured_group_count = 0
        return {
            "offload_index": self.image_offload_count,
            "offloaded_images": dropped,
            "kept_groups": len(self._turn_groups),
            "before_tokens": before_est,
            "after_est_tokens": self.estimate_tokens(),
            "before_images": before_imgs,
            "after_images": self.active_image_count(),
            "before_payload_bytes": before_bytes,
            "after_payload_bytes": self.estimate_payload_bytes(),
        }

    def compact(self, milestone_summary_text: str, *, force_shrink: bool = False) -> dict[str, Any]:
        """Fold older turn groups into one goal-conditioned world milestone."""
        before_groups = len(self._turn_groups)
        before_est = self.estimate_next_turn_tokens()
        before_imgs = self.active_image_count()
        before_bytes = self.estimate_payload_bytes()
        keep_n = (
            max(1, min(self.keep_recent_groups, before_groups) - 1)
            if (force_shrink or before_groups <= self.keep_recent_groups)
            else self.keep_recent_groups
        )
        kept = list(self._turn_groups[-keep_n:]) if keep_n > 0 else []
        self._turn_groups = kept
        while len(self._turn_groups) > 1 and self._exceeds_image_or_payload_limits():
            self._turn_groups.pop(0)

        downgraded_imgs = 0
        if self._exceeds_image_or_payload_limits():
            downgraded_imgs = self._degrade_oldest_images()
        elif force_shrink and len(self._turn_groups) <= 1 and self.active_image_count() > 0:
            drop_target = max(1, self.active_image_count() // 2)
            downgraded_imgs = self._degrade_oldest_images(min_drop=drop_target)

        # Preserve any active reference images into _milestone_msg if their turn group was dropped
        present_urls: set[str] = set()
        for grp in self._turn_groups:
            for msg in grp:
                content = msg.get("content")
                if isinstance(content, list):
                    for pt in content:
                        if isinstance(pt, dict) and pt.get("type") == "image_url":
                            u = str((pt.get("image_url") or {}).get("url", ""))
                            if u:
                                present_urls.add(u)
        missing_refs = [
            (lbl, part)
            for lbl, part in self._active_ref_items
            if str((part.get("image_url") or {}).get("url", "")) not in present_urls
        ]
        ms_body = "## [COMPACTED_WORLD_MILESTONE]\n" + str(milestone_summary_text).strip()
        if missing_refs:
            ref_labels = [
                f"Image {idx}: {lbl if 'TARGET_REFERENCE_IMAGE' in lbl else f'TARGET_REFERENCE_IMAGE ({lbl})'}"
                for idx, (lbl, _part) in enumerate(missing_refs, start=1)
            ]
            header = f"[ATTACHED_IMAGES: {'; '.join(ref_labels)}]\n"
            self._milestone_msg = {
                "role": "user",
                "content": [
                    {"type": "text", "text": header + ms_body},
                    *(part for _, part in missing_refs),
                ],
            }
        else:
            self._milestone_msg = {
                "role": "user",
                "content": ms_body,
            }

        self.compaction_count += 1
        self.last_prompt_tokens = 0
        self._last_measured_group_count = 0
        return {
            "compaction_index": self.compaction_count,
            "dropped_groups": max(0, before_groups - len(self._turn_groups)),
            "kept_groups": len(self._turn_groups),
            "downgraded_images": downgraded_imgs,
            "before_tokens": before_est,
            "after_est_tokens": self.estimate_tokens(),
            "before_images": before_imgs,
            "after_images": self.active_image_count(),
            "before_payload_bytes": before_bytes,
            "after_payload_bytes": self.estimate_payload_bytes(),
        }

    def metrics_dict(self) -> dict[str, Any]:
        cache_rate = (
            round(self.total_cached_tokens / float(self.total_prompt_tokens), 4)
            if self.total_prompt_tokens > 0
            else 0.0
        )
        return {
            "max_context_tokens": self.max_context_tokens,
            "soft_compaction_tokens": self.soft_compaction_tokens,
            "max_active_images": self.max_active_images,
            "max_payload_bytes": self.max_payload_bytes,
            "image_offload_batch": self.image_offload_batch,
            "max_prompt_tokens_seen": self.max_prompt_tokens_seen,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "cache_hit_rate": cache_rate,
            "total_completion_tokens": self.total_completion_tokens,
            "total_reasoning_tokens": self.total_reasoning_tokens,
            "compactions_count": self.compaction_count,
            "image_offload_count": self.image_offload_count,
            "active_turn_groups": len(self._turn_groups),
            "active_images": self.active_image_count(),
            "est_payload_bytes": self.estimate_payload_bytes(),
        }
