"""上传入库的异步编排（自服务与管理层 模块 C）—— 后台线程 + job registry。

架构决策（与用户确认）：用 FastAPI 后台线程（threading.Thread daemon），不用 Celery。
理由：16G 笔记本 OOM 敏感、现存零 Celery 消费者、vlm 路依赖外部云 GPU（SSH 批处理）。
复用 retrieval.main._components 单例取 embedder/vector_store/fulltext_store/storage/
session_local，零新容器。task 函数体保持 Celery 兼容（W10+ 私有化时包一层 @shared_task）。

进程重启丢在途任务 → documents.status（failed/ingested）+ job_log 兜底 + /documents/{id}/retry。

管线复用现成同步函数（parse_one→clean_document→chunk_one→index_one，全是已验证的）。
parser_map 必须注入全 4 路解析器（照 parse/cli.py:_build_parser_map，缺路走"暂未实现"failed）。
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

logger = logging.getLogger(__name__)

# 进度阶段顺序（前端展示用）
STAGES = ("queued", "parsing", "cleaning", "chunking", "indexing", "done")


@dataclass
class JobRecord:
    """单个入库 job 的内存状态（进程级，重启即丢；documents.status 是持久兜底）。"""

    job_id: str
    doc_id: UUID
    status: str = "queued"  # queued|parsing|cleaning|chunking|indexing|done|failed
    error: str | None = None
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None
    # 版本治理：needs_switch=True 时 index 成功后调 finalize_version_switch
    needs_switch: bool = False
    old_doc_id: UUID | None = None

    def to_dict(self) -> dict[str, Any]:
        # 审视 N2：补 needs_switch/old_doc_id，让前端在版本治理场景能渲染"正在替换 v1"。
        return {
            "job_id": self.job_id,
            "doc_id": str(self.doc_id),
            "status": self.status,
            "error": self.error,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "needs_switch": self.needs_switch,
            "old_doc_id": str(self.old_doc_id) if self.old_doc_id else None,
        }


# ── job registry（进程级，线程安全）──
_jobs: dict[str, JobRecord] = {}
_jobs_lock = threading.Lock()


def _set_status(job_id: str, status: str, error: str | None = None) -> None:
    with _jobs_lock:
        rec = _jobs.get(job_id)
        if rec is None:
            return
        rec.status = status
        if error is not None:
            rec.error = error
        if status in ("done", "failed"):
            rec.finished_at = datetime.now(UTC)


def get_job(job_id: str) -> JobRecord | None:
    with _jobs_lock:
        return _jobs.get(job_id)


def list_jobs_by_doc(doc_id: UUID) -> list[JobRecord]:
    with _jobs_lock:
        return [r for r in _jobs.values() if r.doc_id == doc_id]


def _build_parser_map(settings):  # type: ignore[no-untyped-def]
    """构建路由→解析器映射（照 parse/cli.py:_build_parser_map，全 4 路注入）。

    FAST:本机 CPU（PyMuPDF 提取文本层），数字原生 PDF 秒级。
    VLM:云 GPU（MinerU），扫描件/复杂版面走此路（依赖 SSH 到 settings.parse_ssh_host）。
    DIRECT:原文透传（txt/md/code）。NATIVE:docx/pptx/xlsx。
    """
    from parse.core import ParseRoute
    from parse.parsers.direct import DirectParser
    from parse.parsers.fast import FastParser
    from parse.parsers.native import NativeParser
    from parse.parsers.vlm import VlmParser

    fast = FastParser()
    vlm = VlmParser(
        ssh_host=settings.parse_ssh_host,
        remote_workdir=settings.parse_remote_workdir,
        timeout_sec=settings.parse_doc_timeout_sec,
    )
    direct = DirectParser()
    native = NativeParser()
    return {
        ParseRoute.FAST: fast,
        ParseRoute.VLM: vlm,
        ParseRoute.DIRECT: direct,
        ParseRoute.NATIVE: native,
    }


def _run_pipeline(job_id: str, doc_id: UUID, needs_switch: bool, old_doc_id: UUID | None) -> None:
    """后台线程主体：跑 parse→clean→chunk→index 全链路。

    每步独立 commit（单步失败 rollback 不影响已 commit 的前序步骤）。
    版本治理：index 成功后若 needs_switch，调 finalize_version_switch 切指针 + 下架旧版。
    """
    try:
        # 复用 _components 单例（与 retrieval/main.py 一致）
        from retrieval.main import _components

        _components.ensure()
        from ingest.config import get_settings

        settings = get_settings()
        session = _components.session_local()
        storage = _components.storage
        embedder = _components.embedder
        vector_store = _components.vector_store
        fulltext_store = _components.fulltext_store
        parser_map = _build_parser_map(settings)

        try:
            # parse（路由自动：数字 PDF 走 fast 秒级，扫描件走 vlm 依赖云 GPU ~9min/份）
            _set_status(job_id, "parsing")
            from parse.core import parse_one

            parse_one(session=session, storage=storage, doc_id=doc_id, parser_map=parser_map)
            session.commit()

            # clean（doc 级清洗，不改 status，只置 cleaning_flags）
            _set_status(job_id, "cleaning")
            from clean.pipeline import clean_document

            clean_document(session=session, storage=storage, doc_id=doc_id)
            session.commit()

            # chunk（parsed→chunked）
            _set_status(job_id, "chunking")
            from chunk.core import chunk_one

            chunk_one(session=session, storage=storage, doc_id=doc_id)
            session.commit()
            # dedup_chunks 跳过（跨文档优化，P1；单文档上传通常无重复，且需 text_provider 编排）

            # index（chunked→indexed，双写 Milvus+ES）
            # 版本治理场景：新版 is_current=False，需 allow_not_current=True 才不会被 not_current 门禁 skip
            _set_status(job_id, "indexing")
            from index.core import index_one

            index_one(
                session=session,
                storage=storage,
                embedder=embedder,
                vector_store=vector_store,
                fulltext_store=fulltext_store,
                doc_id=doc_id,
                allow_not_current=needs_switch,
            )
            session.commit()

            # 版本治理：index 成功后切指针 + 下架旧版向量（§6.5.5 先索引后切）
            if needs_switch and old_doc_id is not None:
                from ingest.reingest import finalize_version_switch

                finalize_version_switch(
                    session=session,
                    old_doc_id=old_doc_id,
                    new_doc_id=doc_id,
                    vector_store=vector_store,
                    fulltext_store=fulltext_store,
                    audit_session_factory=_components.session_local,
                )

            _set_status(job_id, "done")
            logger.info("pipeline done job=%s doc=%s", job_id, doc_id)
        except Exception as e:
            session.rollback()
            # 审视：index_one 抛异常时不设 status（doc 留 chunked，不像 parse_one 有 _record_failure）。
            # 重新查 doc 标 failed，让持久兜底（进程重启后靠 status 判断）+ /retry 生效。
            # rollback 后原 doc 引用失效，必须 session.get 重查；标 failed 本身包 try 防掩盖原异常。
            try:
                from ingest.models import Document

                doc = session.get(Document, doc_id)
                if doc is not None and doc.status not in ("failed", "indexed"):
                    doc.status = "failed"
                    session.commit()
            except Exception:
                logger.warning("标 doc %s failed 失败（job registry 仍记 failed）", doc_id)
            _set_status(job_id, "failed", error=str(e))
            logger.exception("pipeline failed job=%s doc=%s", job_id, doc_id)
        finally:
            session.close()
    except Exception as e:
        # _components.ensure() 或依赖初始化失败（基础设施不可达）
        _set_status(job_id, "failed", error=f"管线初始化失败: {e}")
        logger.exception("pipeline init failed job=%s doc=%s", job_id, doc_id)


def start_pipeline_task(
    *, doc_id: UUID, needs_switch: bool = False, old_doc_id: UUID | None = None
) -> str:
    """启动后台管线，返回 job_id。

    上传端点在请求内同步完成 reingest_doc（快：算 sha+插 PG+写 MinIO raw+建 doc_acl），
    然后调本函数异步入库管线。
    """
    import uuid

    job_id = uuid.uuid4().hex
    rec = JobRecord(job_id=job_id, doc_id=doc_id, needs_switch=needs_switch, old_doc_id=old_doc_id)
    with _jobs_lock:
        _jobs[job_id] = rec
    t = threading.Thread(
        target=_run_pipeline, args=(job_id, doc_id, needs_switch, old_doc_id), daemon=True
    )
    t.start()
    logger.info("pipeline started job=%s doc=%s needs_switch=%s", job_id, doc_id, needs_switch)
    return job_id


__all__ = [
    "JobRecord",
    "STAGES",
    "get_job",
    "list_jobs_by_doc",
    "start_pipeline_task",
]
