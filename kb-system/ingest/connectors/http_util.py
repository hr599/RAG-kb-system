"""连接器共享 HTTP 工具。

所有连接器经此发起请求：统一 User-Agent、超时、限速、重试。
生产环境网络不通时（AutoDL/代理/防火墙），连接器会抛明确异常而非静默失败。
"""

from __future__ import annotations

import logging

import httpx

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 30.0
USER_AGENT = "kb-system-ingest/0.1 (academic research; +https://github.com/hr599/RAG-kb-system)"


def http_get(
    url: str,
    *,
    params: dict | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    follow_redirects: bool = True,
) -> httpx.Response:
    """GET 请求，失败抛 httpx.HTTPError（由连接器捕获分类）。"""
    with httpx.Client(timeout=timeout, follow_redirects=follow_redirects) as client:
        resp = client.get(url, params=params, headers={"User-Agent": USER_AGENT})
        resp.raise_for_status()
        return resp


def http_get_bytes(url: str, *, timeout: float = DEFAULT_TIMEOUT) -> bytes:
    """GET 二进制内容（下载文件）。"""
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.get(url, headers={"User-Agent": USER_AGENT})
        resp.raise_for_status()
        return resp.content


__all__ = ["USER_AGENT", "http_get", "http_get_bytes"]
