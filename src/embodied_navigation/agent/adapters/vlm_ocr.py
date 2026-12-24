"""基于云端多模态 VLM 的路牌与导览图 OCR 适配器（零本地 OCR 依赖）。"""

from __future__ import annotations

import base64
from collections.abc import Sequence
import io
import json
import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

from embodied_navigation.agent.runtime.llm_transport import JsonDecisionTransport
from embodied_navigation.common.llm_config import LlmClientConfig
from embodied_navigation.localization_mapping.semantic_mapping.anchor_contracts import (
    OcrDetection,
)
from embodied_navigation.localization_mapping.semantic_mapping.dynamic_tag_bridge import (
    crop_track_roi,
)

_OCR_SYSTEM_PROMPT = (
    "你是具身导航场景中的路牌与导览图文字识别器。"
    "请仅提取图像中清晰可见的文字，保留换行。"
    '只回复 1 行紧凑 JSON：{"text":"<逐行原文>","confidence":0.0..1.0}。'
    '若画面中无清晰文字，回复 {"text":"","confidence":0.0}。'
)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json_object(raw_text: str | None) -> dict[str, Any] | None:
    """从原始文本或 Markdown 代码块中提取首个 JSON 对象。"""
    if not isinstance(raw_text, str):
        return None
    text = raw_text.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        pass
    match = _JSON_OBJECT_RE.search(text)
    if match is None:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        return None


def _encode_image_to_data_url(
    image: Any,
    *,
    box_xyxy: tuple[int, int, int, int] | None = None,
    padding_ratio: float = 0.10,
    min_size_px: int = 8,
    jpeg_quality: int = 85,
) -> str | None:
    """将文件路径、PIL 图像或 RGB/BGR numpy 数组按可选框裁剪后编码为 JPEG data URI。"""
    if image is None:
        return None
    from PIL import Image

    pil_img: Image.Image | None = None
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            return None
        with Image.open(path) as loaded:
            pil_img = loaded.convert("RGB")
    elif isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] < 3:
            return None
        pil_img = Image.fromarray(np.asarray(image[:, :, :3], dtype=np.uint8)).convert("RGB")
    elif isinstance(image, Image.Image):
        pil_img = image.convert("RGB")
    else:
        return None

    target = pil_img
    if box_xyxy is not None:
        cropped = crop_track_roi(
            pil_img,
            box_xyxy,
            padding_ratio=padding_ratio,
            min_size_px=min_size_px,
        )
        if cropped is None:
            return None
        target = cropped

    buf = io.BytesIO()
    target.save(buf, format="JPEG", quality=int(max(40, min(95, jpeg_quality))))
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _normalize_box(raw: Sequence[int] | None) -> tuple[int, int, int, int] | None:
    """规范化可选二维包围框为四元整数元组。"""
    if raw is None or len(raw) != 4:
        return None
    return (int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))


class VlmSignageOcrBackend:
    """通过云端多模态 VLM 识别路牌与导览图文字，实现 ``OcrBackend`` 协议。"""

    def __init__(
        self,
        config: LlmClientConfig,
        *,
        transport: JsonDecisionTransport | None = None,
        min_max_tokens: int = 128,
        padding_ratio: float = 0.10,
        min_crop_size_px: int = 8,
        jpeg_quality: int = 85,
    ) -> None:
        self.config = config
        self.transport = transport if transport is not None else JsonDecisionTransport(config)
        self.min_max_tokens = max(32, int(min_max_tokens))
        self.padding_ratio = max(0.0, float(padding_ratio))
        self.min_crop_size_px = max(1, int(min_crop_size_px))
        self.jpeg_quality = int(jpeg_quality)

    def build_request_body(self, data_url: str) -> dict[str, Any]:
        """构造禁用思考模式的单轮 VLM OCR 请求体。"""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _OCR_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "请识别图中的路牌或导览图文字并按 JSON 返回。"},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ]
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": max(self.min_max_tokens, int(self.config.max_tokens)),
            "temperature": 0.0,
            "stream": bool(self.config.stream),
        }
        if self.config.provider == "deepseek":
            body["thinking"] = {"type": "disabled"}
        elif self.config.provider in ("qwen", "qwen3.8-flash"):
            body["enable_thinking"] = False
        if self.config.extra_body:
            body.update(self.config.extra_body)
        return body

    def read_text(
        self,
        image: Any,
        *,
        box_xyxy: Sequence[int] | None = None,
    ) -> OcrDetection:
        """调用云端 VLM 提取整图或指定框内文字；异常或不可识别时安全返回空检测。"""
        norm_box = _normalize_box(box_xyxy)
        try:
            data_url = _encode_image_to_data_url(
                image,
                box_xyxy=norm_box,
                padding_ratio=self.padding_ratio,
                min_size_px=self.min_crop_size_px,
                jpeg_quality=self.jpeg_quality,
            )
        except Exception:
            return OcrDetection(text="", confidence=0.0, box_xyxy=norm_box)
        if not data_url:
            return OcrDetection(text="", confidence=0.0, box_xyxy=norm_box)

        deadline = time.monotonic() + float(self.config.timeout_s)
        try:
            raw_text = self.transport.complete(
                self.build_request_body(data_url),
                deadline=deadline,
                is_complete=lambda value: _extract_json_object(value) is not None,
            )
        except Exception:
            return OcrDetection(text="", confidence=0.0, box_xyxy=norm_box)

        obj = _extract_json_object(raw_text)
        if obj is None:
            return OcrDetection(text="", confidence=0.0, box_xyxy=norm_box)

        text = str(obj.get("text") or "").strip()
        raw_conf = obj.get("confidence", 0.0)
        try:
            conf = float(raw_conf) if not isinstance(raw_conf, bool) else 0.0
        except (TypeError, ValueError):
            conf = 0.0
        if not math.isfinite(conf):
            conf = 0.0
        conf = max(0.0, min(1.0, conf)) if text else 0.0
        return OcrDetection(text=text, confidence=conf, box_xyxy=norm_box)


__all__ = [
    "VlmSignageOcrBackend",
]
