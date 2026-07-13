"""Embedding 客户端（BGE-M3 via TEI，dense + sparse）。

设计 §5.1 / v2 §4.3：BGE-M3 单模型双输出——1024 维 dense（HNSW）+ lexical sparse
（SPARSE_INVERTED_INDEX）。dense 走 TEI `/embed`；sparse 走 TEI `/embed_sparse`
（返回 token→weight）。TEI 部署若未开 sparse，设 `index_enable_sparse=False` 退化纯 dense
（Milvus 仍可建 dense 索引，混合检索降级为纯向量，M4 再评估）。

批处理：调用方传全量 chunk 文本，本客户端内部按 `index_embed_batch`（默认 64）切批打给 TEI。

抽象出 Embedder Protocol：生产用 TEIEmbedder，单测用 FakeEmbedder（确定性、零网络）。
"""

from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import httpx

logger = logging.getLogger(__name__)


@dataclass
class Embedding:
    """单个 chunk 的向量。dense 定长（embed_dim）；sparse 为 token_id→weight（可空）。"""

    dense: list[float]
    sparse: dict[int, float] = field(default_factory=dict)


class Embedder(Protocol):
    """embedding 抽象：一批文本 → 一批 Embedding（顺序对齐）。"""

    def embed(self, texts: list[str]) -> list[Embedding]: ...


class TEIEmbedder:
    """生产 embedder：BGE-M3 via TEI，httpx 同步调用（对齐 parse/chunk 同步管线）。"""

    def __init__(
        self,
        base_url: str,
        *,
        batch_size: int = 64,
        enable_sparse: bool = True,
        dim: int = 1024,
        timeout: float = 120.0,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._batch = batch_size
        self._sparse = enable_sparse
        self._dim = dim
        self._timeout = timeout
        self._client: httpx.Client | None = None  # 懒加载复用连接池（审视 C7）

    def _c(self):  # type: ignore[no-untyped-def]
        import httpx

        if self._client is None:
            # trust_env=False：连 localhost 的 TEI 不走系统代理（Windows 系统代理/V PN 会导致
            # localhost 连接被拒 → ConnectError WinError 10061。真跑踩坑，2026-07-12）
            self._client = httpx.Client(timeout=self._timeout, trust_env=False)
        return self._client

    @classmethod
    def from_settings(cls, settings) -> TEIEmbedder:  # type: ignore[no-untyped-def]
        return cls(
            settings.tei_embed_url,
            batch_size=settings.index_embed_batch,
            enable_sparse=settings.index_enable_sparse,
            dim=settings.embed_dim,
        )

    def embed(self, texts: list[str]) -> list[Embedding]:
        if not texts:
            return []
        out: list[Embedding] = []
        client = self._c()
        for start in range(0, len(texts), self._batch):
            batch = texts[start : start + self._batch]
            dense = self._embed_dense(client, batch)
            sparse = self._embed_sparse(client, batch) if self._sparse else [{}] * len(batch)
            for d, s in zip(dense, sparse, strict=True):
                out.append(Embedding(dense=d, sparse=s))
        return out

    @staticmethod
    def _dense_payload(batch: list[str]) -> dict:
        # normalize=true 显式声明：Milvus dense 用 metric=IP，仅当向量 L2 归一时 IP≈cos
        # （progress M1）。TEI /embed 默认已归一，但显式传避免部署改默认后召回静默劣化。
        return {"inputs": batch, "normalize": True}

    def _embed_dense(self, client, batch: list[str]) -> list[list[float]]:  # type: ignore[no-untyped-def]
        resp = client.post(f"{self._base}/embed", json=self._dense_payload(batch))
        resp.raise_for_status()
        vecs = resp.json()
        for v in vecs:
            if len(v) != self._dim:
                raise ValueError(f"TEI dense 维度 {len(v)} != 期望 {self._dim}")
        return vecs

    def _embed_sparse(self, client, batch: list[str]) -> list[dict[int, float]]:  # type: ignore[no-untyped-def]
        # TEI /embed_sparse 返回 [[{index, value}, ...], ...]
        resp = client.post(f"{self._base}/embed_sparse", json={"inputs": batch})
        resp.raise_for_status()
        result: list[dict[int, float]] = []
        for item in resp.json():
            result.append({int(e["index"]): float(e["value"]) for e in item})
        return result


def _l2_normalize(vec: list[float], dim: int) -> list[float]:
    """L2 归一纯函数（审视 M3）：vec 归一到单位范数；全零时兜底为均匀单位向量。

    抽成模块级纯函数以便单测直接喂全零向量验证兜底分支（原内联逻辑的兜底不可达——
    哈希字节是整数，h[i]/127.5-1.0 永不为 0，norm 恒 > 0，同 session 测试走不到 else）。
    """
    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 0:
        return [x / norm for x in vec]
    # 全零兜底：均匀分布的单位向量（范数 = sqrt(dim * (1/dim)) = 1）
    uniform = 1.0 / math.sqrt(dim)
    return [uniform] * dim


class FakeEmbedder:
    """单测 embedder：由文本哈希派生确定性 dense + sparse，零网络。

    相同文本 → 相同向量（供对账/幂等测试）；不同文本 → 极大概率不同。
    dense 做 L2 归一（审视 B3）：对齐生产 TEIEmbedder 的 normalize=True，使 IP≈cos，
    单测中依赖 dense 分绝对值的断言才可信。原实现只把元素压到 [-1,1] 未归一，与生产偏离。
    """

    def __init__(self, dim: int = 1024, enable_sparse: bool = True) -> None:
        self._dim = dim
        self._sparse = enable_sparse

    def embed(self, texts: list[str]) -> list[Embedding]:
        out: list[Embedding] = []
        for t in texts:
            h = hashlib.sha256(t.encode("utf-8")).digest()
            # 由哈希字节铺满 dim 维，映射到 [-1,1]
            dense = [((h[i % len(h)] / 127.5) - 1.0) for i in range(self._dim)]
            # L2 归一（审视 B3/M3）：对齐生产 normalize=True，使 IP≈cos
            dense = _l2_normalize(dense, self._dim)
            sparse: dict[int, float] = {}
            if self._sparse:
                for i in range(0, min(len(h), 16), 2):
                    tok = (h[i] << 8) | h[i + 1]
                    # 守卫 0 权重（审视 B3）：原 `round(...) or 0.001` 把合法 0 篡改为 0.001，
                    # 改变 sparse 结构；0 权重的 token 不插入。
                    w = round(h[i] / 255.0, 4)
                    if w > 0:
                        sparse[tok] = w
            out.append(Embedding(dense=dense, sparse=sparse))
        return out


__all__ = ["Embedder", "Embedding", "FakeEmbedder", "TEIEmbedder"]
