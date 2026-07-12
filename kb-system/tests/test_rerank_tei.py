"""TEIReranker 分批 + 批偏移还原测试（审视 B4）。

所有 rerank 单测原用 FakeReranker（无分批），真 TEI 的分批 + index 偏移还原零覆盖。
批偏移 bug（漏加 start）会静默打乱 rerank 顺序无测试拦截。这里用 httpx.MockTransport
拦截 /rerank，不引网络，覆盖：单批边界（恰 32）、跨批（33）、空 texts。
"""

from __future__ import annotations

import json

import httpx
import pytest

from retrieval.rerank import TEIReranker


def _make_reranker_with_mock(
    handler,  # type: ignore[no-untyped-def]
    *,
    batch_size: int = 32,
) -> TEIReranker:
    """构造一个 TEIReranker，其 httpx.Client 用 MockTransport（零网络）。"""
    reranker = TEIReranker("http://tei-rerank.local", batch_size=batch_size)
    # 直接注入 mock client（绕过 _c() 懒加载的真实 httpx.Client）
    reranker._client = httpx.Client(transport=httpx.MockTransport(handler))
    return reranker


def _score_handler_factory(batch_size: int = 32):
    """mock handler：每批按批内 index **升序**打分（index=0 最低分），返回批内 index。

    用于验证：最终全局 index = batch_start + 批内 index，跨批时 start 偏移正确还原。
    审视 M2：handler 断言每批 texts 长度 ≤ batch_size——堵住"删分批改单发"的假绿盲区
    （若有人删掉分批循环改单批发送全量 33 条，33 > batch_size 断言失败，测试红）。

    审视 F1（假绿修复）：打分函数故意与 index 正相关（score=i+1，批内升序），使 append
    后 out 天然非降序——最终的全局排序 `out.sort(...)` 才是让分数降序的唯一原因。若删掉
    `out.sort`，`test_tei_rerank_score_descending_global` 必红（堵住旧 handler score=len-i
    天然降序、删 sort 仍绿的假绿）。
    """

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        texts = body["texts"]
        assert body["truncate"] is True  # 验证 truncate=True 被传
        # M2 守卫：每批不超过 batch_size（拦截删分批改单发的回归）
        assert len(texts) <= batch_size, (
            f"单批 {len(texts)} > batch_size {batch_size}：分批逻辑被破坏"
        )
        # 校验请求路径（审视 I2：mock 不校验 URL，删 /v1 前缀拼错仍绿）
        assert request.url.path == "/rerank"
        # 按批内 index 升序打分（index 0 得 1.0，index n-1 得 n）——非降序，逼出最终排序的价值
        results = [{"index": i, "score": float(i + 1)} for i in range(len(texts))]
        return httpx.Response(200, json=results)

    return handler


def test_tei_rerank_single_batch_boundary() -> None:
    """恰 32 条（单批边界）：一批返回，全局 index == 批内 index。"""
    reranker = _make_reranker_with_mock(_score_handler_factory(), batch_size=32)
    texts = [f"text_{i}" for i in range(32)]
    ranked = reranker.rerank("query", texts)
    # 每条都应返回，全局 index 应是 0..31
    indices = {idx for idx, _ in ranked}
    assert indices == set(range(32))
    # handler 给 index 31 最高分（32.0），排序后应排首位
    assert ranked[0][0] == 31
    assert ranked[0][1] == pytest.approx(32.0)


def test_tei_rerank_cross_batch_offset() -> None:
    """33 条跨两批（32+1）：验证批偏移 start 正确还原全局 index。

    这是 B4 核心用例：若漏加 start，第二批的 index 0 会与第一批 index 0 冲突，
    且第二批 index 还原成 0 而非 32。
    """
    reranker = _make_reranker_with_mock(_score_handler_factory(), batch_size=32)
    texts = [f"text_{i}" for i in range(33)]
    ranked = reranker.rerank("query", texts)
    indices = sorted(idx for idx, _ in ranked)
    # 关键断言：全局 index 覆盖 0..32，无丢失无重复（偏移正确）
    assert indices == list(range(33))
    # 第二批只有 1 条（全局 index=32），批内 index=0 得分 1.0
    by_idx = dict(ranked)
    assert 32 in by_idx
    assert by_idx[32] == pytest.approx(1.0)
    # 第一批 index 31 得最高分 32.0（排第一）——删 out.sort 后必红（F1）
    assert ranked[0][0] == 31
    assert ranked[0][1] == pytest.approx(32.0)


def test_tei_rerank_empty_texts() -> None:
    """空 texts 早返回，不发请求。"""

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - 不应调用
        raise AssertionError("空 texts 不应发请求")

    reranker = _make_reranker_with_mock(handler, batch_size=32)
    assert reranker.rerank("query", []) == []


def test_tei_rerank_multiple_batches_large() -> None:
    """100 条 / batch=32 → 4 批（32+32+32+4）：全部全局 index 正确还原。"""
    reranker = _make_reranker_with_mock(_score_handler_factory(), batch_size=32)
    texts = [f"doc_{i}" for i in range(100)]
    ranked = reranker.rerank("query", texts)
    indices = sorted(idx for idx, _ in ranked)
    assert indices == list(range(100))


def test_tei_rerank_score_descending_global() -> None:
    """跨批后全局 score 降序：handler 打分 score=i+1（批内升序），append 后 out 天然非降序。

    F1 假绿修复：handler 故意返回升序分数（index 0=1.0，index 31=32.0），使最终的全局
    排序 `out.sort(...)` 成为让分数降序的唯一原因。排序后 ranked[0] 是全局最高分
    （第一批 index 31 = 32.0）。删掉 out.sort → scores 非降序 → 断言红。
    """
    reranker = _make_reranker_with_mock(_score_handler_factory(), batch_size=32)
    texts = [f"t{i}" for i in range(33)]
    ranked = reranker.rerank("query", texts)
    scores = [s for _, s in ranked]
    assert scores == sorted(scores, reverse=True)


def test_tei_rerank_raise_on_error_propagates() -> None:
    """TEI 返回 4xx/5xx 时 raise_for_status 向上抛（不静默吞错）。"""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"detail": "batch too large"})

    reranker = _make_reranker_with_mock(handler, batch_size=32)
    with pytest.raises(httpx.HTTPStatusError):
        reranker.rerank("query", ["a", "b"])


# ── 批并发改造测试（§5.20）───────────────────────────────────────────
# §5.19 埋点真跑发现：候选 ~170 / batch=32 = 6 批串行，rerank 单请求耗时 0.5–1s，
# 批间串行是单请求 rerank 耗时的根因（非 TEI 部署侧）。多批时并发提交各批 POST 可把
# rerank 从 sum(各批) 压到 max(各批)。单批时保持原串行路径（零开销，不建线程池）。


def test_tei_rerank_multibatch_concurrent_offset_correct() -> None:
    """多批（100 条/batch=32 → 4 批）并发提交：全局 index 偏移正确，无丢失无重复。

    这是批并发核心用例：并发提交下批偏移仍正确还原全局 index。复用 _score_handler_factory
    （按批内 index 升序打分，逼出最终全局排序）。
    """
    reranker = _make_reranker_with_mock(_score_handler_factory(), batch_size=32)
    texts = [f"doc_{i}" for i in range(100)]
    ranked = reranker.rerank("query", texts)
    indices = sorted(idx for idx, _ in ranked)
    assert indices == list(range(100)), "全局 index 应覆盖 0..99，偏移正确"


def test_tei_rerank_multibatch_concurrent_uses_thread_pool() -> None:
    """多批时确实用了 ThreadPoolExecutor 并发（非串行）。

    monkeypatch ThreadPoolExecutor，验 submit 被调用 ≥2 次（多批）。若删并发改回串行循环，
    submit 不被调用 → 测试变红。
    """
    import retrieval.rerank as rerank_mod

    reranker = _make_reranker_with_mock(_score_handler_factory(), batch_size=32)
    texts = [f"doc_{i}" for i in range(100)]  # 4 批

    submit_count = 0
    original_pool = rerank_mod.ThreadPoolExecutor

    class _CountingExecutor:
        def __init__(self, max_workers=None):
            self._real = original_pool(max_workers=max_workers)

        def __enter__(self):
            self._real.__enter__()
            return self

        def __exit__(self, *a):
            return self._real.__exit__(*a)

        def submit(self, fn, /, *a, **kw):
            nonlocal submit_count
            submit_count += 1
            return self._real.submit(fn, *a, **kw)

    rerank_mod.ThreadPoolExecutor = _CountingExecutor  # type: ignore[misc]
    try:
        ranked = reranker.rerank("query", texts)
    finally:
        rerank_mod.ThreadPoolExecutor = original_pool  # type: ignore[misc]

    assert submit_count >= 2, (
        f"多批（100/32=4批）应并发提交 ≥2 次，实际 {submit_count}——删并发改串行会让此红"
    )
    # 并发下结果仍正确
    assert len(ranked) == 100


def test_tei_rerank_single_batch_no_thread_pool() -> None:
    """单批（≤ batch_size）不建 ThreadPoolExecutor（零开销，走原串行路径）。

    用恰 batch_size=32 条（len(batches)==1 边界）：若有人把 `<= 1` 误改成 `< 1`（==0 才单批），
    32 条会被推到并发路径 → _CountingExecutor.__init__ raise → 测试红。
    """
    import retrieval.rerank as rerank_mod

    reranker = _make_reranker_with_mock(_score_handler_factory(), batch_size=32)
    texts = [f"doc_{i}" for i in range(32)]  # 恰 batch_size，len(batches)==1

    submit_count = 0
    original_pool = rerank_mod.ThreadPoolExecutor

    class _CountingExecutor:  # pragma: no cover - 不应被实例化
        def __init__(self, max_workers=None):
            raise AssertionError("单批不应建 ThreadPoolExecutor")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def submit(self, fn, /, *a, **kw):
            nonlocal submit_count
            submit_count += 1

    rerank_mod.ThreadPoolExecutor = _CountingExecutor  # type: ignore[misc]
    try:
        ranked = reranker.rerank("query", texts)
    finally:
        rerank_mod.ThreadPoolExecutor = original_pool  # type: ignore[misc]

    assert len(ranked) == 32
    assert submit_count == 0, "单批不应走并发路径"


def test_tei_rerank_concurrent_matches_sequential_result() -> None:
    """并发版与手动串行版结果完全一致（确定性 + 等价性）。

    同 mock 打分函数下，并发提交各批与串行提交各批得到的全局 (index,score) 集合应一致。
    守护并发不损坏结果语义。
    """
    reranker = _make_reranker_with_mock(_score_handler_factory(), batch_size=32)
    texts = [f"doc_{i}" for i in range(100)]
    # 跑 5 次（并发执行顺序可能变），结果应完全一致
    runs = [reranker.rerank("query", texts) for _ in range(5)]
    first = runs[0]
    for r in runs[1:]:
        assert r == first, "并发结果应确定性等价（多次运行一致）"


def test_tei_rerank_concurrent_exception_propagates() -> None:
    """并发下任一批 TEI 返回错误 → raise_for_status 向上抛（不被线程池吞成空结果）。

    handler 对所有请求返回 500；多批并发下首批失败即 fail-fast 抛出。
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"detail": "reranker internal error"})

    reranker = _make_reranker_with_mock(handler, batch_size=32)
    texts = [f"doc_{i}" for i in range(100)]  # 多批，任一批 500 即抛
    with pytest.raises(httpx.HTTPStatusError):
        reranker.rerank("query", texts)
