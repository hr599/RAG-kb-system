"""FakeEmbedder 替身忠实度测试（审视 B3）+ _l2_normalize 纯函数测试（审视 M3）。

生产 TEIEmbedder 显式 normalize=True，FakeEmbedder 的 dense 必须同样 L2 归一，
否则依赖 dense 分绝对值的单测断言不可信、且与生产行为偏离（替身忠实度盲区）。
"""

from __future__ import annotations

import math

import pytest

from index.embedder import FakeEmbedder, _l2_normalize


def _l2_norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def test_fake_embedder_dense_is_l2_normalized() -> None:
    """B3：FakeEmbedder dense 的 L2 范数 ≈ 1.0（对齐生产 normalize=True）。"""
    emb = FakeEmbedder(dim=1024, enable_sparse=False)
    results = emb.embed(["hello world", "另一段文本", "", "a"])
    assert len(results) == 4
    for r in results:
        assert _l2_norm(r.dense) == pytest.approx(1.0)


def test_fake_embedder_dense_deterministic() -> None:
    """相同文本 → 相同向量（对账/幂等测试前提不变）。"""
    emb = FakeEmbedder(dim=128, enable_sparse=False)
    a = emb.embed(["same text"])[0]
    b = emb.embed(["same text"])[0]
    assert a.dense == b.dense


def test_fake_embedder_sparse_no_zero_weight() -> None:
    """B3：sparse 不含被篡改的 0 权重（原 `round(...) or 0.001` bug）。"""
    emb = FakeEmbedder(dim=16, enable_sparse=True)
    # 多条文本提高命中哈希字节为 0 的概率
    results = emb.embed([f"text_{i}" for i in range(200)])
    for r in results:
        for tok, w in r.sparse.items():
            assert w > 0, f"token {tok} 权重 {w} 应 > 0（不应是 0 被篡改成 0.001）"


def test_l2_normalize_zero_vector_fallback_unit() -> None:
    """M3：全零向量兜底为均匀单位向量（直接测纯函数，非假绿）。

    原内联逻辑的兜底不可达（哈希字节是整数，分量永不为 0）。抽成 _l2_normalize 纯函数后，
    可直接喂全零向量验证 else 分支：结果应为 dim 个 1/sqrt(dim)，范数=1。
    """
    dim = 64
    result = _l2_normalize([0.0] * dim, dim)
    assert len(result) == dim
    assert _l2_norm(result) == pytest.approx(1.0)
    # 均匀性：每个分量相等
    assert all(v == pytest.approx(result[0]) for v in result)
    assert result[0] == pytest.approx(1.0 / math.sqrt(dim))


def test_l2_normalize_normal_case() -> None:
    """M3：正常向量归一到单位范数。"""
    result = _l2_normalize([3.0, 4.0], dim=2)  # 范数 5 → 归一后 [0.6, 0.8]
    assert _l2_norm(result) == pytest.approx(1.0)
    assert result[0] == pytest.approx(0.6)
    assert result[1] == pytest.approx(0.8)
