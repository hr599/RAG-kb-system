"""Rerank 客户端（bge-reranker-v2-m3 via TEI，设计 §5.2）。

融合后的 ~50 候选过 rerank，取 top_k（默认 8）。TEI rerank 端点：
    POST {tei_rerank_url}/rerank   body {"query": str, "texts": [str, ...]}
    → [{"index": i, "score": s}, ...]（按 score 降序）
本客户端统一返回 [(orig_index, score), ...] 按 score 降序，调用方据此重排候选。

Reranker Protocol：生产 TEIReranker；离线 FakeReranker（词重叠确定性打分，零网络）。
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import httpx

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    def rerank(self, query: str, texts: list[str]) -> list[tuple[int, float]]: ...


class TEIReranker:
    """生产 reranker：bge-reranker-v2-m3 via TEI，httpx 同步。"""

    def __init__(self, base_url: str, *, batch_size: int = 32, timeout: float = 60.0) -> None:
        self._base = base_url.rstrip("/")
        self._batch = batch_size
        self._timeout = timeout
        self._client: httpx.Client | None = None  # 懒加载复用连接池（审视 C7）

    def _c(self):  # type: ignore[no-untyped-def]
        import httpx

        if self._client is None:
            # trust_env=False：连 localhost 的 TEI 不走系统代理（同 embedder，2026-07-12 踩坑）
            self._client = httpx.Client(timeout=self._timeout, trust_env=False)
        return self._client

    @classmethod
    def from_settings(cls, settings) -> TEIReranker:  # type: ignore[no-untyped-def]
        # TEI max_client_batch_size=32（同 embed），超限 422；故分批 ≤32。
        return cls(settings.tei_rerank_url, batch_size=getattr(settings, "index_embed_batch", 32))

    def _rerank_batch(self, client, query: str, batch: list[str], start: int):  # type: ignore[no-untyped-def]
        """单批 POST /rerank → [(全局 index, score), ...]（批偏移已回加）。

        抽出供单批直调与多批并发复用：批内逻辑（post + raise_for_status + 偏移还原）只有一处真相源。
        """
        resp = client.post(
            f"{self._base}/rerank",
            # truncate=true：child 文本可能超 reranker 最大序列长，交由服务端截断而非报错
            json={"query": query, "texts": batch, "truncate": True},
        )
        resp.raise_for_status()
        return [(start + int(e["index"]), float(e["score"])) for e in resp.json()]

    def rerank(self, query: str, texts: list[str]) -> list[tuple[int, float]]:
        if not texts:
            return []
        client = self._c()
        starts = list(range(0, len(texts), self._batch))
        batches = [(s, texts[s : s + self._batch]) for s in starts]

        if len(batches) <= 1:
            # 单批：直接调用，不建线程池（零开销）。fuse_top=50/batch=32 → 常见 2 批，
            # 候选 <32 时单批（如 top_k 回填后少量候选），此时并发无意义且有线程池开销。
            out = [self._rerank_batch(client, query, b, s) for s, b in batches]
        else:
            # 多批：§5.20 埋点真跑发现候选 ~170/32=6 批串行是 rerank 耗时根因
            # （rerank 0.5–1s / 6 批）。并发提交各批把 rerank 从 sum(各批) 压到 max(各批)。
            # ThreadPoolExecutor 模块级 import（便于测试 monkeypatch 验并发路径）。
            with ThreadPoolExecutor(max_workers=min(len(batches), 8)) as pool:
                futs = [pool.submit(self._rerank_batch, client, query, b, s) for s, b in batches]
                out = [f.result() for f in futs]

        flat = [pair for batch_out in out for pair in batch_out]
        flat.sort(key=lambda x: (-x[1], x[0]))
        return flat


class FakeReranker:
    """离线 reranker：query 与 text 的词重叠 / |query 词| 作分（0–1，确定性）。"""

    def rerank(self, query: str, texts: list[str]) -> list[tuple[int, float]]:
        q_terms = {t for t in query.lower().split() if t}
        scored: list[tuple[int, float]] = []
        for i, t in enumerate(texts):
            d_terms = {w for w in t.lower().split() if w}
            overlap = len(q_terms & d_terms)
            score = overlap / len(q_terms) if q_terms else 0.0
            scored.append((i, score))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored


__all__ = ["FakeReranker", "Reranker", "TEIReranker"]
