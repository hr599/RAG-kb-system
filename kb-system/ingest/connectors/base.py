"""连接器框架基类（v2 §2.1）。

每个连接器负责从单一数据源拉取公开文档，统一产出 RawDoc 流，交给 ingest.core.ingest_one。
断点续传是硬要求（v2 §2 DoD）：state 写 JSON 到 ingest_state_dir，--resume 时从 last_cursor 续。

设计：
    - fetch() -> Iterator[RawDoc]：子类实现，按 cursor 推进产出文档
    - run(limit, resume, dry_run)：驱动循环，调 ingest_one，每 N 个更新 state
    - state 文件：{source: {last_cursor, count}}，每次成功入库后更新

子类只需实现 fetch() 与 cursor 语义；run/state/限速在基类。
"""

from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from ingest.config import Settings, get_settings
from ingest.core import IngestResult, ingest_one
from ingest.storage import RawStorage

logger = logging.getLogger(__name__)


@dataclass
class RawDoc:
    """连接器产出的原始文档单元。

    content 是字节，source/ext/mime 喂给 ingest_one；source_uri 记血缘。
    meta 存连接器特有信息（页数、filing 类型等），M1 不入库，留作日志/调试。
    """

    content: bytes
    source: str
    ext: str
    mime: str | None = None
    source_uri: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConnectorState:
    """单连接器的断点续传状态。"""

    last_cursor: str | int | None = None
    count: int = 0  # 本次运行（或累计）成功入库数


@dataclass
class RunStats:
    """run() 返回的统计。"""

    source: str
    fetched: int = 0
    ingested: int = 0  # 实际新入库（非去重）
    deduped: int = 0  # 去重命中
    skipped: int = 0  # dry_run 或 fetch 跳过
    last_cursor: str | int | None = None


class BaseConnector(ABC):
    """连接器抽象基类。

    子类需设置：
        source: 来源标识（如 cninfo）
        并实现 fetch(resume_from) -> Iterator[RawDoc]
        fetch 内部应从 resume_from 游标继续（None 表示从头）
    """

    source: str = "base"
    # 默认请求最小间隔（秒），巨潮等需 ≤2 req/s → 0.5s。子类可覆盖。
    min_request_interval: float = 0.5

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.state_dir = Path(self.settings.ingest_state_dir)

    # ── 子类实现 ───────────────────────────────────────────────────
    @abstractmethod
    def fetch(self, resume_from: str | int | None, limit: int | None) -> Iterator[RawDoc]:
        """拉取文档流。

        Args:
            resume_from: 上次断点游标（None=从头开始）
            limit: 最多产出多少个（None=无限制）

        Yields:
            RawDoc

        每产出一个文档前调用 self.throttle() 控速。
        cursor 语义由子类定义（页码/offset/id 等），通过 update_cursor 反馈。
        """
        ...

    # ── 断点续传 ───────────────────────────────────────────────────
    @property
    def state_file(self) -> Path:
        return self.state_dir / f"{self.source}.json"

    def load_state(self) -> ConnectorState:
        """读取持久化 state；不存在返回初始态。"""
        if not self.state_file.exists():
            return ConnectorState()
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            return ConnectorState(last_cursor=data.get("last_cursor"), count=data.get("count", 0))
        except (json.JSONDecodeError, OSError):
            logger.warning("state 文件损坏，从头开始: %s", self.state_file)
            return ConnectorState()

    def save_state(self, state: ConnectorState) -> None:
        """持久化 state。"""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(
            json.dumps(
                {"last_cursor": state.last_cursor, "count": state.count}, ensure_ascii=False
            ),
            encoding="utf-8",
        )

    # ── 限速 ───────────────────────────────────────────────────────
    def throttle(self) -> None:
        """请求限速：保证两次请求间隔 ≥ min_request_interval。"""
        if self.min_request_interval <= 0:
            return
        time.sleep(self.min_request_interval)

    # ── 驱动循环 ───────────────────────────────────────────────────
    def run(
        self,
        session: Session,
        storage: RawStorage,
        *,
        limit: int | None = None,
        resume: bool = False,
        dry_run: bool = False,
        state_every: int = 10,
    ) -> RunStats:
        """驱动拉取 + 入库循环。

        Args:
            session: DB session
            storage: 原始层存储
            limit: 最多入库多少个（None=无限）
            resume: 是否从断点续传（否则从 state 重新开始）
            dry_run: 只 fetch 不入库（不写 MinIO/PG/state）
            state_every: 每入库多少个文档持久化一次 state

        Returns:
            RunStats
        """
        state = self.load_state() if resume else ConnectorState()
        resume_from = state.last_cursor if resume else None

        stats = RunStats(source=self.source, last_cursor=resume_from)
        cursor = resume_from

        try:
            for doc in self.fetch(resume_from=resume_from, limit=limit):
                stats.fetched += 1

                if dry_run:
                    stats.skipped += 1
                    logger.info("[dry-run] %s fetched %s", self.source, doc.source_uri or doc.ext)
                    continue

                result: IngestResult = ingest_one(
                    session=session,
                    storage=storage,
                    content=doc.content,
                    source=doc.source,
                    ext=doc.ext,
                    mime=doc.mime,
                    source_uri=doc.source_uri,
                )
                session.commit()

                if result.deduped:
                    stats.deduped += 1
                else:
                    stats.ingested += 1

                # 游标推进：子类在 fetch 内可通过 doc.meta["cursor"] 反馈，否则用 fetched 计数
                cursor = doc.meta.get("cursor", stats.fetched)
                state.last_cursor = cursor
                state.count += 1
                stats.last_cursor = cursor

                # 定期持久化 state（断点续传粒度）
                if state.count % state_every == 0:
                    self.save_state(state)

                if limit is not None and stats.fetched >= limit:
                    break
        finally:
            # 无论正常结束还是中断，都持久化最新 state
            if not dry_run:
                state.last_cursor = cursor
                self.save_state(state)

        logger.info(
            "%s run done: fetched=%d ingested=%d deduped=%d skipped=%d cursor=%s",
            self.source,
            stats.fetched,
            stats.ingested,
            stats.deduped,
            stats.skipped,
            stats.last_cursor,
        )
        return stats


__all__ = ["BaseConnector", "ConnectorState", "RawDoc", "RunStats"]
