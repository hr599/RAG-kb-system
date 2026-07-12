"""_build_golden.py 分层抽样 + candidates 输出测试（M4 Phase 2g）。

RAGAS TestsetGenerator 真跑依赖 ragas（[eval] 可选组，未装）+ LiteLLM，无法离线测。
本测试覆盖**可离线验证的纯逻辑**：分层抽样比例 + candidates.jsonl schema 输出。
RAGAS 生成器做成可注入回调（mock 替身验管线连通）。

标注规则见 eval/golden/ANNOTATION_GUIDE.md。
"""

from __future__ import annotations

import json
from pathlib import Path

from eval._build_golden import _SOURCE_RATIO, sample_stratified, write_candidates


def test_source_ratio_sums_to_one() -> None:
    """分层抽样配比之和应为 1.0（否则抽样总数对不上）。"""
    total = sum(_SOURCE_RATIO.values())
    assert abs(total - 1.0) < 1e-9, f"配比和 {total} != 1.0"


def test_sample_stratified_respects_ratio() -> None:
    """sample_stratified 按配比分配配额（各源数量 ≈ total * ratio）。"""
    # 模拟 PG manifest：每源 100 篇文档
    manifest = {src: [f"{src}_doc_{i}" for i in range(100)] for src in _SOURCE_RATIO}
    allocation = sample_stratified(manifest, total=100, seed=42)
    # 各源分配数 ≈ 100 * ratio（允许 ±1 舍入误差）
    for src, ratio in _SOURCE_RATIO.items():
        expected = round(100 * ratio)
        assert abs(allocation[src] - expected) <= 1, (
            f"{src}: 期望 ~{expected}（ratio {ratio}），实际 {allocation[src]}"
        )
    # 总和 = total
    assert sum(allocation.values()) == 100


def test_sample_stratified_caps_at_available() -> None:
    """某源可用文档不足配额时，截断到可用数（不越界）。"""
    manifest = {"cninfo": ["d1"], "arxiv": ["d1", "d2"], "github": ["d1"], "office_synth": ["d1"]}
    allocation = sample_stratified(manifest, total=100, seed=42)
    # cninfo 只有 1 篇，配额 40 但截断到 1
    assert allocation["cninfo"] <= 1, "可用文档不足时应截断"
    assert all(allocation[s] <= len(manifest[s]) for s in _SOURCE_RATIO), "不应超过可用文档数"


def test_sample_stratified_deterministic_with_seed() -> None:
    """相同 seed 多次抽样结果一致（可复现）。"""
    manifest = {src: [f"{src}_{i}" for i in range(50)] for src in _SOURCE_RATIO}
    a1 = sample_stratified(manifest, total=60, seed=123)
    a2 = sample_stratified(manifest, total=60, seed=123)
    assert a1 == a2, "相同 seed 应确定性"


def test_write_candidates_schema(tmp_path: Path) -> None:
    """write_candidates 输出 jsonl，每行 schema 对齐 ANNOTATION_GUIDE。

    schema：qid / query / gold_doc_ids / gold_chunk_ids / source / type。
    """
    out = tmp_path / "candidates.jsonl"
    candidates = [
        {
            "qid": "cand-001",
            "query": "营收增长原因",
            "gold_doc_ids": ["doc-aaa"],
            "gold_chunk_ids": ["chunk-111"],
            "source": "cninfo",
            "type": "informational",
        },
        {
            "qid": "cand-002",
            "query": "BERT 模型架构",
            "gold_doc_ids": ["doc-bbb"],
            "gold_chunk_ids": ["chunk-222"],
            "source": "arxiv",
            "type": "informational",
        },
    ]
    n = write_candidates(candidates, out)
    assert n == 2
    # 读回验证 schema
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    for line in lines:
        row = json.loads(line)
        for key in ("qid", "query", "gold_doc_ids", "gold_chunk_ids", "source", "type"):
            assert key in row, f"缺字段 {key}"


def test_build_candidates_uses_injected_qa_generator(tmp_path: Path) -> None:
    """build_candidates 接受可注入 qa_generator（mock 替身），验 RAGAS 调用管线连通。

    RAGAS TestsetGenerator 依赖 ragas（未装）+ LiteLLM，无法离线真跑。把生成器做成
    可注入回调：测试注入 mock，验 build_candidates 调用它 + 写出 candidates.jsonl。
    """
    from eval._build_golden import build_candidates

    # mock qa_generator：接收 (doc_id, content) 列表，返回候选 QA
    def mock_qa_gen(docs: list[tuple[str, str]]) -> list[dict]:
        return [
            {
                "qid": f"cand-{i}",
                "query": f"关于 {doc_id} 的问题",
                "gold_doc_ids": [doc_id],
                "gold_chunk_ids": [],
                "source": "test",
                "type": "informational",
            }
            for i, (doc_id, _) in enumerate(docs)
        ]

    out = tmp_path / "candidates.jsonl"
    # build_candidates 用 mock generator + mock manifest（绕过 PG/MinIO 依赖）
    mock_manifest = {src: [f"{src}_doc_{i}" for i in range(10)] for src in _SOURCE_RATIO}
    n = build_candidates(
        total=20,
        out=out,
        qa_generator=mock_qa_gen,
        manifest=mock_manifest,
        content_reader=lambda doc_id: f"content of {doc_id}",
    )
    assert n > 0, "应用 mock generator 生成候选"
    assert out.exists()
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == n


# ── §5.25 D1：_load_manifest_from_pg / _load_content_from_minio 真实现 ──
# 原 NotImplementedError 占位，本轮补真逻辑。用 mock session/storage 验管线连通（不连真 PG/MinIO）。


def test_load_manifest_from_pg_groups_by_source(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """_load_manifest_from_pg 从 PG 读 documents 表，按 source 分组返回 {source: [doc_id]}。

    只读 is_current=True 的文档（对齐索引口径）。
    """
    from eval._build_golden import _load_manifest_from_pg

    # mock session.execute 返回 (source, doc_id) 行
    class _MockResult:
        def all(self):
            return [
                ("cninfo", "00000000-0000-0000-0000-000000000001"),
                ("cninfo", "00000000-0000-0000-0000-000000000002"),
                ("arxiv", "00000000-0000-0000-0000-000000000003"),
            ]

    class _MockSession:
        def execute(self, stmt):
            return _MockResult()

        def close(self):
            pass

    def _mock_sessionmaker():
        return lambda: _MockSession()

    monkeypatch.setattr("eval._build_golden.get_settings", lambda: None, raising=False)
    monkeypatch.setattr("ingest.db.get_sessionmaker", _mock_sessionmaker)
    # ingest.config.get_settings 在函数内 import，patch 它
    monkeypatch.setattr("ingest.config.get_settings", lambda: None)

    manifest = _load_manifest_from_pg()
    assert manifest["cninfo"] == [
        "00000000-0000-0000-0000-000000000001",
        "00000000-0000-0000-0000-000000000002",
    ]
    assert manifest["arxiv"] == ["00000000-0000-0000-0000-000000000003"]


def test_load_content_from_minio_reads_via_storage(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """_load_content_from_minio 返回的 reader 调 MinioParsedStorage.read_content_md。"""
    from eval._build_golden import _load_content_from_minio

    class _MockStorage:
        def __init__(self, settings):
            pass

        def read_content_md(self, doc_id):
            return f"content for {doc_id}"

    monkeypatch.setattr("ingest.config.get_settings", lambda: None)
    monkeypatch.setattr("parse.storage.MinioParsedStorage", _MockStorage)

    reader = _load_content_from_minio()
    from uuid import UUID

    doc_id = UUID("00000000-0000-0000-0000-000000000001")
    assert reader(str(doc_id)) == f"content for {doc_id}"
