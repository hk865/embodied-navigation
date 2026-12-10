"""LLM 传输重试与官方指标账本测试共用的最小配置构造辅助。"""

from __future__ import annotations

from embodied_navigation.common.llm_config import LlmClientConfig


def _make_cfg(
    *,
    provider: str = "opencode",
    model: str = "deepseek-v4.1-flash",
    base_url: str = "https://example.invalid/v1",
    timeout_s: float = 10.0,
    stream: bool = False,
) -> LlmClientConfig:
    """构造测试用最小客户端配置。"""
    return LlmClientConfig(
        provider=provider,
        model=model,
        base_url=base_url,
        api_key="test-key",
        timeout_s=timeout_s,
        stream=stream,
    )
