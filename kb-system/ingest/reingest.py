"""版本治理（自服务与管理层 模块 D）—— reingest_doc + finalize_version_switch。

schema 已在 migration 0003 就绪（logical_key/version/is_current 三元组 +
UNIQUE(logical_key,version) + 部分唯一索引 ix_documents_logical_key_current）。
本模块补齐"命中同一逻辑文档但内容变 → 插新版 + 切指针 + 旧版向量下架"的运行时逻辑。

三分支策略（草图 §6.2）：
  1. 字节完全相同（sha256 命中已有行）→ 去重 no-op（ingest_one 的既有分支）。
  2. 同一逻辑文档、内容变了（logical_key 命中当前版，sha256 不同）→ 插新版本行，
     版本指针切换（§6.5.5 推荐先索引后切：新版以 is_current=False 入库，跑完管线
     index_one 成功后再 finalize_version_switch 翻指针）。
  3. 全新逻辑文档（logical_key 无当前版）→ 普通 ingest_one。

关键正确性（务必照做，草图 §6.5）：
  - §6.5.1 flip-then-insert：finalize_version_switch 同事务先翻旧 is_current=False
    再标新 True。PG 部分唯一索引 ix_documents_logical_key_current（ON logical_key
    WHERE is_current）逐语句检查——先翻旧释放槽位（此时 0 个 current），再插/标新
    占用槽位（1 个 current）。新版入库时 is_current=False 正好不占槽位，可与旧版
    （仍 true）共存，等管线跑完再切。
  - §6.5.2 旧版向量必须显式下架：版本切换产生新 doc_id，index_one(new) 只删/写
    new doc_id 的 chunk；旧 doc_id 的向量残留在 Milvus/ES。必须 delete_by_doc(旧doc_id)。
    查询期 L3 的 is_current 检查（authz/core.py:133）是运行期防线（旧版即使残留也查不出），
    向量下架是主防线（避免检索白白命中旧版又拒绝）——双保险，纵深防御。
  - §6.5.3 旧版 PG 行保留：is_current=False 留作血缘/审计，只从检索存储下架。
  - §6.5.4 ACL 继承：新版默认继承旧版 acl_groups/classification（除非上传者显式改），
    避免"换版后权限丢失"。
  - §6.5.5 先索引后切指针：消除"当前版无内容"窗口。新版 is_current=False 跑管线，
    index_one 成功（doc.status=indexed）后才 finalize 切指针。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from uuid import UUID, uuid4

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ingest.core import compute_sha256, ingest_one
from ingest.models import DocAcl, Document
from ingest.storage import RawStorage, raw_object_key

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReingestResult:
    """reingest_doc 的返回。status 区分三分支：

    - "duplicate"：字节完全相同（sha256 命中），no-op。
    - "new"：全新逻辑文档（logical_key 无当前版），走了普通 ingest_one。
    - "new_version"：同逻辑文档内容变，插了新版本行。needs_switch=True 表示
      管线跑完后需调 finalize_version_switch 切指针 + 下架旧版向量。
    """

    status: str
    doc_id: UUID
    sha256: str
    # 仅 new_version 有意义：
    old_doc_id: UUID | None = None
    old_version: int | None = None
    new_version: int | None = None
    needs_switch: bool = False


def _ext_from_filename(filename: str) -> str:
    """从文件名取扩展名（不含点号，小写）。空则返回空串（raw_object_key 兜底 'bin'）。"""
    name = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    if "." not in name:
        return ""
    return name.rsplit(".", 1)[-1].lower()


def reingest_doc(
    *,
    session: Session,
    storage: RawStorage,
    content: bytes,
    filename: str,
    logical_key: str,
    tenant_id: str = "default",
    target_groups: list[str] | None = None,
    classification: int | None = None,
    uploader_id: str | None = None,
) -> ReingestResult:
    """上传入库的版本感知入口（三分支策略，草图 §6.2/§6.4）。

    本函数只做"算 sha + 判分支 + 插 PG + 写 MinIO raw + 建 doc_acl 行"——快操作，
    在 HTTP 请求内同步完成。后续 parse→clean→chunk→index 异步管线由 tasks.py 编排。

    Args:
        session: SQLAlchemy Session（本函数内部 commit；调用方负责 close）。
        storage: 原始层存储。
        content: 文档字节。
        filename: 文件名（取扩展名用）。
        logical_key: 逻辑文档键（业务身份键）。由上传端点算
            hash(tenant_id + 首个 target_group + normalized_filename) 或显式取父文档的。
        tenant_id: 租户。
        target_groups: 目标授权组。None 时继承旧版（分支3）或用空（分支2）。
        classification: 密级。None 时继承旧版（分支3）或用 0（分支2）。
        uploader_id: 上传者 user_id（写入 documents.owner_id）。

    Returns:
        ReingestResult。
    """
    sha = compute_sha256(content)
    ext = _ext_from_filename(filename)

    # ── 分支1：字节完全相同 → 去重 no-op ──────────────────────────
    existing = session.scalar(select(Document).where(Document.sha256 == sha))
    if existing is not None:
        logger.info(
            "reingest dedup hit sha256=%s doc_id=%s logical_key=%s", sha[:8], existing.doc_id, logical_key
        )
        return ReingestResult(status="duplicate", doc_id=existing.doc_id, sha256=sha)

    # ── 找当前版（靠部分唯一索引，至多一行）──────────────────────
    cur = session.scalar(
        select(Document).where(Document.logical_key == logical_key, Document.is_current.is_(True))
    )

    # ── 分支2：全新逻辑文档 → 普通 ingest_one ─────────────────────
    if cur is None:
        groups = target_groups or []
        cls = classification if classification is not None else 0
        r = ingest_one(
            session=session,
            storage=storage,
            content=content,
            source="upload",
            ext=ext,
            tenant_id=tenant_id,
            classification=cls,
            acl_groups=groups,
            logical_key=logical_key,
            owner_id=uploader_id,
        )
        # 建 doc_acl 行（权威）；ingest_one 只填了列快照
        for g in groups:
            session.add(DocAcl(doc_id=r.doc_id, group_id=g, perm=1))
        session.commit()
        logger.info(
            "reingest new logical_key=%s doc_id=%s groups=%s", logical_key, r.doc_id, groups
        )
        return ReingestResult(status="new", doc_id=r.doc_id, sha256=sha)

    # ── 分支3：同逻辑文档内容变 → 插新版本（is_current=False，先索引后切）───
    # §6.5.4 ACL 继承：默认继承旧版 acl_groups/classification（除非上传者显式改）。
    groups = target_groups if target_groups is not None else list(cur.acl_groups or [])
    cls = classification if classification is not None else cur.classification

    # 写 MinIO 原始层（与 ingest_one 一致：先 MinIO 后 PG）——在版本号计算前，一次即可
    storage.put_raw(raw_object_key("upload", sha, ext), content)

    # 审视 B3：版本号 max(version)+1 存在 TOCTOU 并发竞态（两并发上传各算出同 new_version，
    # 撞 UNIQUE(logical_key,version)）。catch IntegrityError 重查 max_v 重试一次；仍冲突抛明确异常。
    # 上传并发概率极低（dev/演示场景），单次重试足以覆盖；真高并发需 PG advisory lock（后续优化）。
    from sqlalchemy.exc import IntegrityError

    max_attempts = 2
    new_doc_id = uuid4()
    new_doc: Document | None = None
    new_version = 0
    for attempt in range(1, max_attempts + 1):
        max_v = session.scalar(
            select(func.max(Document.version)).where(Document.logical_key == logical_key)
        )
        new_version = (max_v or cur.version) + 1
        new_doc = Document(
            doc_id=new_doc_id,
            sha256=sha,
            source="upload",
            mime=None,
            size_bytes=len(content),
            tenant_id=cur.tenant_id,
            classification=cls,
            acl_groups=groups,
            status="ingested",
            version=new_version,
            logical_key=logical_key,
            is_current=False,  # ★ §6.5.5 先索引后切：暂不占 current 槽位，与旧版（仍 true）共存
            owner_id=uploader_id,
        )
        session.add(new_doc)
        try:
            session.flush()
            break  # 成功
        except IntegrityError as e:
            session.rollback()
            if attempt >= max_attempts:
                raise RuntimeError(
                    f"版本号冲突：logical_key={logical_key} 插入 version={new_version} "
                    f"连续 {max_attempts} 次撞 UNIQUE（并发上传同逻辑文档？）"
                ) from e
            logger.warning(
                "reingest 版本号冲突 attempt=%s logical_key=%s v=%s，重查 max 重试",
                attempt, logical_key, new_version,
            )
            new_doc_id = uuid4()  # 新 doc_id 重试

    assert new_doc is not None  # flush 成功才到这
    # 建 doc_acl 行（继承旧版权限）
    for g in groups:
        session.add(DocAcl(doc_id=new_doc_id, group_id=g, perm=1))
    session.commit()

    logger.info(
        "reingest new_version logical_key=%s old_doc_id=%s(v%s) new_doc_id=%s(v%s, not current)",
        logical_key, cur.doc_id, cur.version, new_doc_id, new_version,
    )
    return ReingestResult(
        status="new_version",
        doc_id=new_doc_id,
        sha256=sha,
        old_doc_id=cur.doc_id,
        old_version=cur.version,
        new_version=new_version,
        needs_switch=True,
    )


def finalize_version_switch(
    *,
    session: Session,
    old_doc_id: UUID,
    new_doc_id: UUID,
    vector_store,
    fulltext_store,
    audit_session_factory=None,
    actor_user_id: str | None = None,
) -> None:
    """版本指针切换 + 旧版向量下架（草图 §6.5，index_one 成功后调）。

    前置：new_doc_id 的管线已跑完、status=indexed（"先索引后切"，§6.5.5）。

    步骤：
      1. flip-then-insert（§6.5.1）：同事务先翻旧 is_current=False，再标新 True。
         PG 部分唯一索引逐语句检查——先翻旧释放槽位、再标新占槽位，通过。
      2. 旧版向量显式下架（§6.5.2）：传**旧** doc_id（注意不是新 doc_id）。
         查询期 L3 is_current 检查是运行期防线，向量下架是主防线——双保险。
      3. 旧版 PG 行保留（§6.5.3）：is_current=False 留作血缘/审计，不从 PG 删。
      4. 审计埋点（可选，传 audit_session_factory）。

    Args:
        session: 业务 Session（本函数内部 commit 指针切换）。
        old_doc_id/new_doc_id: 旧/新版本 doc_id。
        vector_store/fulltext_store: Milvus/ES 存储（下架旧版向量）。
        audit_session_factory: 审计用 sessionmaker（独立 session，不被业务事务牵连）。
        actor_user_id: 操作者（审计）。
    """
    old = session.get(Document, old_doc_id)
    new = session.get(Document, new_doc_id)
    if old is None or new is None:
        raise ValueError(f"版本切换找不到文档: old={old_doc_id} new={new_doc_id}")
    if old.logical_key != new.logical_key:
        raise ValueError(
            f"版本切换 logical_key 不匹配: old={old.logical_key} new={new.logical_key}"
        )
    # 前置状态校验（审视 B2）：防止并发/重试场景下重复 finalize 撞部分唯一索引。
    # 正常前置态：old.is_current=True（待翻）、new.is_current=False（待标）。
    # 若 old 已是 False 或 new 已是 True，说明切换可能已被执行过（重试/并发），明确报错
    # 而非依赖 PG IntegrityError（那样用户只看到 500，无法诊断）。
    if not old.is_current:
        raise ValueError(
            f"版本切换 old={old_doc_id} 已非 current（切换可能已执行过，拒绝重复 finalize）"
        )
    if new.is_current:
        raise ValueError(
            f"版本切换 new={new_doc_id} 已是 current（无需切换，可能并发冲突）"
        )
    # 版本单调性校验（审视第2轮 important）：防 retry + 并发双候选场景下"版本倒退"。
    # 场景：v2 候选 failed → v3 候选成功并切指针（current=v3）→ retry v2 → finalize(old=v3,new=v2)
    # 若无此校验，会把 current 从高版本 v3 回退到低版本 v2（语义错）。
    # retry 时 old_doc_id 现查的是"当前版"（可能是 v3），new 是待切候选（v2），v2.version < v3.version
    # → 明确拒绝，让用户知道"已有更高版本 v3 在位，v2 无法成为当前版"。
    if new.version <= old.version:
        raise ValueError(
            f"版本切换拒绝倒退：new={new_doc_id}(v{new.version}) 不高于 "
            f"old={old_doc_id}(v{old.version})（已有更高版本在位，此候选无法成为当前版）"
        )

    # 1. flip-then-insert：先翻旧 false，再标新 true（§6.5.1）
    #    部分唯一索引逐语句检查：翻旧后此 logical_key 有 0 个 current（合法），标新后 1 个。
    old.is_current = False
    new.is_current = True
    session.commit()

    # 2. 旧版向量显式下架（§6.5.2，传旧 doc_id；纵深防御，不依赖查询期过滤）
    #    审视 I2：下架失败提为 error 级（不再静默 warning）——旧版向量残留会让对账永报
    #    mismatch、虚增 n_acl_filtered、Milvus/ES 无效往返。查询期 is_current 兜底保证不漏出，
    #    但主防线失败必须可观测（运维据此发现并清理孤儿向量）。
    cleanup_errors: list[str] = []
    try:
        vector_store.delete_by_doc(str(old_doc_id))
    except Exception as e:
        cleanup_errors.append(f"Milvus: {e}")
        logger.error(
            "finalize: 旧版 %s Milvus 下架失败（查询期 is_current 兜底不漏出，但向量残留需运维清理）: %s",
            old_doc_id, e, exc_info=True,
        )
    try:
        fulltext_store.delete_by_doc(str(old_doc_id))
    except Exception as e:
        cleanup_errors.append(f"ES: {e}")
        logger.error(
            "finalize: 旧版 %s ES 下架失败（查询期 is_current 兜底不漏出，但向量残留需运维清理）: %s",
            old_doc_id, e, exc_info=True,
        )

    logger.info(
        "version_switch logical_key=%s old=%s(v%s)→new=%s(v%s) cleanup_errors=%s",
        new.logical_key, old_doc_id, old.version, new_doc_id, new.version,
        cleanup_errors or "none",
    )

    # 3. 旧版 PG 行保留（is_current=false，作血缘/审计）——不 delete。
    # 4. 审计
    if audit_session_factory is not None:
        try:
            from authz.audit import log_audit

            log_audit(
                audit_session_factory,
                user_id=actor_user_id,
                action="admin_op",
                query_text=f"[version_switch {new.logical_key} v{old.version}→v{new.version}]",
            )
        except Exception as e:
            logger.warning("finalize: 版本切换审计失败: %s", e)


__all__ = ["ReingestResult", "reingest_doc", "finalize_version_switch"]
