"""Rerank 客户端（bge-reranker-v2-m3 via TEI，设计 §5.2）。

融合后的 ~50 候选过 rerank，取 top_k（默认 8）。TEI rerank 端点：
    POST {tei_rerank_url}/rerank   body {"query": str, "texts": [str, ...]}
    → [{"index": i, "score": s}, ...]（按 score 降序）
本客户端统一返回 [(orig_index, score), ...] 按 score 降序，调用方据此重排候选。

Reranker Protocol：生产 TEIReranker；离线 FakeReranker（词重叠确定性打分，零网络）。
"""

from __future__ import annotations

import logging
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
            self._client = httpx.Client(timeout=self._timeout)
        return self._client

    @classmethod
    def from_settings(cls, settings) -> TEIReranker:  # type: ignore[no-untyped-def]
        # TEI max_client_batch_size=32（同 embed），超限 422；故分批 ≤32。
        return cls(settings.tei_rerank_url, batch_size=getattr(settings, "index_embed_batch", 32))

    def rerank(self, query: str, texts: list[str]) -> list[tuple[int, float]]:
        if not texts:
            return []
        out: list[tuple[int, float]] = []
        client = self._c()
        for start in range(0, len(texts), self._batch):
            batch = texts[start : start + self._batch]
            # truncate=true：child 文本可能超 reranker 最大序列长，交由服务端截断而非报错
            resp = client.post(
                f"{self._base}/rerank",
                json={"query": query, "texts": batch, "truncate": True},
            )
            resp.raise_for_status()
            for e in resp.json():
                # index 是批内下标，回加批偏移还原为全局下标
                out.append((start + int(e["index"]), float(e["score"])))
        out.sort(key=lambda x: (-x[1], x[0]))
        return out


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
