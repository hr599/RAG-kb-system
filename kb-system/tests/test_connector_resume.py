"""连接器断点续传契约单测（用 fake connector，不依赖外部服务）。

验证 DoD：每个来源连接器有断点续传（v2 §2 DoD）。
核心场景：fetch 中断 → state 持久化 → --resume 从断点继续 → 已入库部分不重复。
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from sqlalchemy import select

from ingest.connectors.base import BaseConnector, RawDoc
from ingest.models import Document


class FakeConnector(BaseConnector):
    """测试用连接器：产出 N 个确定性文档，cursor 用整数序号。

    模拟中断：通过 stop_at 控制在第几个文档抛异常。
    """

    source = "fake"
    min_request_interval = 0  # 测试不限速

    def __init__(self, total: int = 20, stop_at: int | None = None, state_dir=None) -> None:
        # 跳过父类 __init__ 的 settings 读取，直接设 state_dir
        from pathlib import Path

        class _S:
            ingest_state_dir = state_dir or Path("/tmp/test-ingest-state-fake")

        self.settings = _S()  # type: ignore[assignment]
        self.state_dir = Path(self.settings.ingest_state_dir)
        self.total = total
        self.stop_at = stop_at

    def fetch(self, resume_from: str | int | None, limit: int | None) -> Iterator[RawDoc]:
        start = int(resume_from) if resume_from is not None else 0
        end = self.total if limit is None else min(start + limit, self.total)
        for i in range(start, end):
            if self.stop_at is not None and i == self.stop_at:
                raise RuntimeError(f"simulated interruption at {i}")
            self.throttle()
            yield RawDoc(
                content=f"fake-doc-{i}".encode(),
                source="fake",
                ext="txt",
                source_uri=f"fake://doc/{i}",
                meta={"cursor": i + 1},  # cursor 指向下一个
            )


def test_run_full_no_resume(db_session, mem_storage, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """无中断完整运行：入库全部文档，state 写到最后 cursor。"""
    conn = FakeConnector(total=5, state_dir=tmp_path)
    stats = conn.run(db_session, mem_storage)

    assert stats.fetched == 5
    assert stats.ingested == 5
    assert stats.deduped == 0
    assert stats.last_cursor == 5

    # state 已持久化
    state = conn.load_state()
    assert state.last_cursor == 5
    assert state.count == 5


def test_resume_after_interruption(db_session, mem_storage, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """DoD 核心：中断后 --resume 从断点继续，已入库部分不重复。"""
    # 第一次运行：跑到第 3 个文档时中断
    conn1 = FakeConnector(total=10, stop_at=3, state_dir=tmp_path)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        conn1.run(db_session, mem_storage)

    # 中断前已入库 3 个（cursor 0,1,2）
    docs = db_session.scalars(select(Document).where(Document.source == "fake")).all()
    assert len(docs) == 3

    # state 在中断点已持久化（last_cursor = 3）
    state = conn1.load_state()
    assert state.last_cursor == 3

    # 第二次运行：--resume，从 cursor=3 继续，产出剩余 7 个
    conn2 = FakeConnector(total=10, state_dir=tmp_path)
    stats = conn2.run(db_session, mem_storage, resume=True)

    assert stats.fetched == 7  # 只 fetch 剩余 7 个（3..9）
    assert stats.ingested == 7
    assert stats.deduped == 0
    assert stats.last_cursor == 10

    # 最终 manifest 共 10 个，无重复
    all_docs = db_session.scalars(select(Document).where(Document.source == "fake")).all()
    assert len(all_docs) == 10
    # 内容唯一（无重复 doc_id）
    contents = {d.sha256 for d in all_docs}
    assert len(contents) == 10


def test_resume_without_prior_state_starts_fresh(db_session, mem_storage, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """无 state 文件时 --resume 等同从头开始。"""
    conn = FakeConnector(total=3, state_dir=tmp_path)
    stats = conn.run(db_session, mem_storage, resume=True)
    assert stats.fetched == 3
    assert stats.last_cursor == 3


def test_dry_run_does_not_persist(db_session, mem_storage, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """--dry-run 只 fetch 不入库、不写 state。"""
    conn = FakeConnector(total=5, state_dir=tmp_path)
    stats = conn.run(db_session, mem_storage, dry_run=True)

    assert stats.fetched == 5
    assert stats.ingested == 0
    assert stats.skipped == 5

    # 未入库
    docs = db_session.scalars(select(Document).where(Document.source == "fake")).all()
    assert len(docs) == 0
    # state 未写
    assert not conn.state_file.exists()


def test_limit_caps_fetch(db_session, mem_storage, tmp_path) -> None:
    """--limit 限制 fetch 数量。"""
    conn = FakeConnector(total=20, state_dir=tmp_path)
    stats = conn.run(db_session, mem_storage, limit=5)
    assert stats.fetched == 5
    assert stats.last_cursor == 5


def test_state_survives_restart(db_session, mem_storage, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """state 文件持久化，新 connector 实例能读到。"""
    conn1 = FakeConnector(total=10, state_dir=tmp_path)
    conn1.run(db_session, mem_storage, limit=4)

    # 新实例（模拟进程重启）
    conn2 = FakeConnector(total=10, state_dir=tmp_path)
    state = conn2.load_state()
    assert state.last_cursor == 4
    assert state.count == 4


def test_dedup_across_resume(db_session, mem_storage, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """resume 时若游标回退导致重复内容，去重生效。"""
    # 构造 cursor 回退场景：第一次到 5，第二次 resume 但人为把 state 改回 3
    conn = FakeConnector(total=10, state_dir=tmp_path)
    conn.run(db_session, mem_storage, limit=5)  # cursor 到 5，入库 5 个

    # 人为回退 state
    from ingest.connectors.base import ConnectorState

    conn.save_state(ConnectorState(last_cursor=3, count=3))

    # resume 从 3 开始，会重新 fetch 3,4（已存在）+ 5..9
    conn2 = FakeConnector(total=10, state_dir=tmp_path)
    stats = conn2.run(db_session, mem_storage, resume=True)

    # 3,4 去重；5..9 新入库
    assert stats.deduped == 2
    assert stats.ingested == 5
    # 总量仍为 10（无重复行）
    all_docs = db_session.scalars(select(Document).where(Document.source == "fake")).all()
    assert len(all_docs) == 10
    return None
