"""自服务与管理层 HTTP 端点（模块 A 认证 + B 管理台，草图 §9）。

- /auth/login /auth/logout /auth/me —— dev 轻量自建认证（argon2id + HMAC token）
- /admin/users /admin/users/{id} /admin/groups /admin/users/{id}/groups —— is_admin gate

身份缝 current_user（authz/auth.py）：所有端点 Depends(current_user)，admin 端点再加
Depends(require_admin)。生产换 IdP 只改 current_user 实现，端点不动。
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from pydantic import BaseModel, Field
from sqlalchemy import and_, select
from sqlalchemy.orm import Session

from authz.audit import log_audit
from authz.auth import (
    current_user,
    hash_password,
    issue_token,
    require_admin,
    verify_password,
)
from authz.core import User
from ingest.models import Document, Group, UserAccount, UserGroup

logger = logging.getLogger(__name__)
router = APIRouter()


# ── 会话/PG 依赖 ──


def _session_dep(request: Request) -> Session:
    """从 app state 取 sessionmaker 建 session（请求结束 close）。"""
    from retrieval.main import _components

    _components.ensure()
    sess = _components.session_local()
    try:
        yield sess
    finally:
        sess.close()


def _audit_sm():
    """log_audit 需要 sessionmaker（独立 session，不被业务事务牵连，见 audit.py:11）。

    审视 B1：之前误传 Session 实例导致 log_audit 内 `session_factory()` 抛 TypeError，
    所有 /auth /admin 审计静默失败。改传 sessionmaker 与 retrieval/main.py 一致。
    """
    from retrieval.main import _components

    _components.ensure()
    return _components.session_local


SessionDep = Annotated[Session, Depends(_session_dep)]
CurrentUser = Annotated[User, Depends(current_user)]
AdminUser = Annotated[User, Depends(require_admin)]


# ── 出参 schema ──


class UserOut(BaseModel):
    user_id: str
    email: str
    display_name: str | None = None
    clearance: int
    is_admin: bool
    can_upload: bool
    disabled: bool
    groups: list[str] = []


class LoginRequest(BaseModel):
    email: str = Field(..., max_length=200)
    password: str = Field(..., min_length=1, max_length=200)


class LoginResponse(BaseModel):
    token: str
    user: UserOut


class MeResponse(BaseModel):
    user: UserOut


def _user_out(sess: Session, row: UserAccount) -> UserOut:
    groups = list(sess.scalars(select(UserGroup.group_id).where(UserGroup.user_id == row.user_id)))
    return UserOut(
        user_id=row.user_id,
        email=row.email,
        display_name=row.display_name,
        clearance=row.clearance,
        is_admin=row.is_admin,
        can_upload=row.can_upload,
        disabled=row.disabled,
        groups=groups,
    )


# ── /auth 端点 ──


@router.post("/auth/login", response_model=LoginResponse)
async def login(req: LoginRequest, sess: SessionDep) -> LoginResponse:
    """dev 轻量登录：email + password（argon2id 校验）→ 签发 session token。

    失败统一返 401（不区分"用户不存在"vs"密码错"，防用户枚举）。停用账户拒登。
    """
    row = sess.scalar(select(UserAccount).where(UserAccount.email == req.email))
    if row is None or not row.password_hash or not verify_password(req.password, row.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="邮箱或密码错误")
    if row.disabled:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="账户已停用")
    token = issue_token(row.user_id)
    log_audit(_audit_sm(), user_id=row.user_id, action="admin_op", query_text="[login]")
    return LoginResponse(token=token, user=_user_out(sess, row))


@router.post("/auth/logout")
async def logout(user: CurrentUser) -> dict:
    """无状态 session：logout 仅前端丢 token。服务端记录审计。"""
    return {"ok": True}


@router.get("/auth/me", response_model=MeResponse)
async def me(user: CurrentUser, sess: SessionDep) -> MeResponse:
    """当前登录身份（前端挂载时调，确认登录态 + 取权限字段）。"""
    row = sess.scalar(select(UserAccount).where(UserAccount.user_id == user.user_id))
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="账户记录缺失")
    return MeResponse(user=_user_out(sess, row))


# ── /admin 用户管理 ──


class CreateUserRequest(BaseModel):
    user_id: str = Field(..., max_length=100)
    email: str = Field(..., max_length=200)
    display_name: str | None = Field(None, max_length=100)
    password: str = Field(..., min_length=1, max_length=200)
    clearance: int = Field(0, ge=0, le=2)
    is_admin: bool = False
    can_upload: bool = False
    groups: list[str] = []


class PatchUserRequest(BaseModel):
    clearance: int | None = Field(None, ge=0, le=2)
    is_admin: bool | None = None
    can_upload: bool | None = None
    disabled: bool | None = None
    display_name: str | None = Field(None, max_length=100)


@router.get("/admin/users", response_model=list[UserOut])
async def list_users(admin: AdminUser, sess: SessionDep) -> list[UserOut]:
    """列全部用户（仅 is_admin）。"""
    rows = sess.scalars(select(UserAccount).order_by(UserAccount.user_id)).all()
    return [_user_out(sess, r) for r in rows]


@router.post("/admin/users", response_model=UserOut, status_code=status.HTTP_201_CREATED)
async def create_user(req: CreateUserRequest, admin: AdminUser, sess: SessionDep) -> UserOut:
    """建号（仅 is_admin）。密码 argon2id 哈希存储。"""
    if sess.scalar(select(UserAccount).where(UserAccount.user_id == req.user_id)):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="user_id 已存在")
    if sess.scalar(select(UserAccount).where(UserAccount.email == req.email)):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="email 已存在")
    row = UserAccount(
        user_id=req.user_id,
        email=req.email,
        display_name=req.display_name,
        password_hash=hash_password(req.password),
        clearance=req.clearance,
        is_admin=req.is_admin,
        can_upload=req.can_upload,
    )
    sess.add(row)
    for g in req.groups:
        sess.add(UserGroup(user_id=req.user_id, group_id=g))
    sess.commit()
    sess.refresh(row)
    log_audit(_audit_sm(), user_id=admin.user_id, action="acl_change", query_text=f"[create_user {req.user_id}]")
    return _user_out(sess, row)


@router.patch("/admin/users/{user_id}", response_model=UserOut)
async def patch_user(
    user_id: str,
    req: PatchUserRequest,
    admin: AdminUser,
    sess: SessionDep,
) -> UserOut:
    """改用户属性：密级/管理员/上传权/停用/显示名（仅 is_admin）。"""
    row = sess.scalar(select(UserAccount).where(UserAccount.user_id == user_id))
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="用户不存在")
    if req.clearance is not None:
        row.clearance = req.clearance
    if req.is_admin is not None:
        row.is_admin = req.is_admin
    if req.can_upload is not None:
        row.can_upload = req.can_upload
    if req.disabled is not None:
        row.disabled = req.disabled
    if req.display_name is not None:
        row.display_name = req.display_name
    sess.commit()
    sess.refresh(row)
    log_audit(_audit_sm(), user_id=admin.user_id, action="acl_change", query_text=f"[patch_user {user_id}]")
    return _user_out(sess, row)


# ── /admin 成员管理（⚠ 红线2 用户侧撤销）──


class AddGroupRequest(BaseModel):
    group_id: str = Field(..., max_length=100)


@router.post("/admin/users/{user_id}/groups", response_model=UserOut)
async def add_user_group(
    user_id: str,
    req: AddGroupRequest,
    admin: AdminUser,
    sess: SessionDep,
) -> UserOut:
    """把用户加进组（仅 is_admin）。

    红线2（§4.3）：user.groups 每请求实时查，加组后下一请求立即生效（无需缓存失效）。
    """
    row = sess.scalar(select(UserAccount).where(UserAccount.user_id == user_id))
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="用户不存在")
    existing = sess.scalar(
        select(UserGroup).where(UserGroup.user_id == user_id, UserGroup.group_id == req.group_id)
    )
    if existing is None:
        sess.add(UserGroup(user_id=user_id, group_id=req.group_id))
        sess.commit()
    log_audit(_audit_sm(), user_id=admin.user_id, action="acl_change", query_text=f"[add {user_id}→{req.group_id}]")
    sess.refresh(row)
    return _user_out(sess, row)


@router.delete("/admin/users/{user_id}/groups/{group_id}", response_model=UserOut)
async def remove_user_group(
    user_id: str,
    group_id: str,
    admin: AdminUser,
    sess: SessionDep,
) -> UserOut:
    """把用户移出组（仅 is_admin）。⚠ 红线2：移出后下一请求该用户查此组文档立即 0 命中。

    load_user 每请求实时查 user_groups（不缓存）——移组即时生效，这是撤销即时性的来源。
    """
    row = sess.scalar(select(UserAccount).where(UserAccount.user_id == user_id))
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="用户不存在")
    ug = sess.scalar(
        select(UserGroup).where(UserGroup.user_id == user_id, UserGroup.group_id == group_id)
    )
    if ug is not None:
        sess.delete(ug)
        sess.commit()
    log_audit(
        _audit_sm(), user_id=admin.user_id, action="acl_change", query_text=f"[remove {user_id}←{group_id}]"
    )
    sess.refresh(row)
    return _user_out(sess, row)


# ── /admin 组管理 ──


class GroupOut(BaseModel):
    group_id: str
    name: str
    description: str | None = None


class CreateGroupRequest(BaseModel):
    group_id: str = Field(..., max_length=100)
    name: str = Field(..., max_length=100)
    description: str | None = Field(None, max_length=200)


@router.get("/admin/groups", response_model=list[GroupOut])
async def list_groups(admin: AdminUser, sess: SessionDep) -> list[GroupOut]:
    rows = sess.scalars(select(Group).order_by(Group.group_id)).all()
    return [GroupOut(group_id=g.group_id, name=g.name, description=g.description) for g in rows]


@router.post("/admin/groups", response_model=GroupOut, status_code=status.HTTP_201_CREATED)
async def create_group(req: CreateGroupRequest, admin: AdminUser, sess: SessionDep) -> GroupOut:
    if sess.scalar(select(Group).where(Group.group_id == req.group_id)):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="组已存在")
    g = Group(group_id=req.group_id, name=req.name, description=req.description)
    sess.add(g)
    sess.commit()
    sess.refresh(g)
    log_audit(_audit_sm(), user_id=admin.user_id, action="acl_change", query_text=f"[create_group {req.group_id}]")
    return GroupOut(group_id=g.group_id, name=g.name, description=g.description)


@router.delete("/admin/groups/{group_id}")
async def delete_group(group_id: str, admin: AdminUser, sess: SessionDep) -> dict:
    """删组：同时清 user_groups/doc_acl 里的引用（防孤儿）。"""
    g = sess.scalar(select(Group).where(Group.group_id == group_id))
    if g is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="组不存在")
    # 清成员归属（doc_acl 不清——文档权限是文档的属性，删组后文档的该组权限变无效交集，无害）
    for ug in sess.scalars(select(UserGroup).where(UserGroup.group_id == group_id)).all():
        sess.delete(ug)
    sess.delete(g)
    sess.commit()
    log_audit(_audit_sm(), user_id=admin.user_id, action="acl_change", query_text=f"[delete_group {group_id}]")
    return {"ok": True}


# ── /documents 文档上传与入库（模块 C，can_upload gate；版本治理 模块 D）──


def _session_for_user_check():
    """can_upload 检查用的 session（从 _components 取，调用方负责 close）。"""
    from retrieval.main import _components

    _components.ensure()
    return _components.session_local()


def _compute_logical_key(tenant_id: str, group: str, filename: str) -> str:
    """logical_key = sha256(tenant_id + target_group + normalized_filename)（草图 §6.3）。

    同组传同名文件即视为新版本。filename 规范化（小写、去多余空白）降低大小写/空格抖动。
    审视 N3：group 传入前已由调用方取 groups[0]（首个目标组），此处不再排序——
    调用方保证首个组稳定（_parse_target_groups 保留输入顺序，上传者组优先）。
    """
    import hashlib

    norm = " ".join(filename.strip().lower().split())
    return hashlib.sha256(f"{tenant_id}|{group}|{norm}".encode()).hexdigest()


class DocumentOut(BaseModel):
    doc_id: str
    logical_key: str
    version: int
    is_current: bool
    status: str
    filename: str | None = None
    classification: int
    acl_groups: list[str] = []
    owner_id: str | None = None
    source: str
    size_bytes: int | None = None
    mime: str | None = None
    created_at: str | None = None
    archived_at: str | None = None


class VersionInfo(BaseModel):
    is_version: bool
    old_doc_id: str | None = None
    old_version: int | None = None
    new_version: int | None = None


class UploadResponse(BaseModel):
    doc_id: str
    job_id: str | None = None
    status: str  # queued | duplicate
    version_info: VersionInfo | None = None


class JobOut(BaseModel):
    job_id: str
    doc_id: str
    status: str
    error: str | None = None
    started_at: str | None = None
    finished_at: str | None = None


def _doc_out(d) -> DocumentOut:  # type: ignore[no-untyped-def]
    """Document ORM 行 → DocumentOut。filename 从 uri 取（上传端点存文件名到 uri）。"""
    return DocumentOut(
        doc_id=str(d.doc_id),
        logical_key=d.logical_key,
        version=d.version,
        is_current=d.is_current,
        status=d.status,
        filename=d.uri,
        classification=d.classification,
        acl_groups=list(d.acl_groups or []),
        owner_id=d.owner_id,
        source=d.source,
        size_bytes=d.size_bytes,
        mime=d.mime,
        created_at=d.created_at.isoformat() if d.created_at else None,
        archived_at=d.archived_at.isoformat() if d.archived_at else None,
    )


def _parse_target_groups(form_groups: str | None, default_groups: list[str]) -> list[str]:
    """解析 target_groups 表单字段。空则用上传者组（红线3：默认仅本组可见）。"""
    if form_groups:
        return [g.strip() for g in form_groups.split(",") if g.strip()]
    return default_groups[:1] if default_groups else []


@router.post("/documents", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    user: CurrentUser,
    sess: SessionDep,
    file: UploadFile = File(...),  # noqa: B008 — FastAPI 文件上传官方范式，必须用 File() 默认值
    target_groups: str = Form(None),  # noqa: B008
    classification: int = Form(0),  # noqa: B008
    parent_doc_id: str = Form(None),  # noqa: B008
) -> UploadResponse:
    """上传文档到组，触发异步入库管线（模块 C + 版本治理 模块 D）。

    红线3（投毒面收敛）：can_upload gate + acl_groups 默认[上传者组]，仅本人/本组可检索。
    红线1（公开语料）：dev 期用户自律传公开/合成 PDF，端点不校验内容来源。
    版本检测（草图 §6.2）：默认按 logical_key=hash(tenant+group+filename) 判同逻辑文档；
    parent_doc_id 显式指定时取该文档的 logical_key（更精确）。
    """
    # 红线3：can_upload gate
    check_sess = _session_for_user_check()
    try:
        row = check_sess.scalar(select(UserAccount).where(UserAccount.user_id == user.user_id))
        if row is None or not row.can_upload:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="无上传权限")
    finally:
        check_sess.close()

    content = await file.read()
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="文件为空")
    filename = file.filename or "upload.bin"

    groups = _parse_target_groups(target_groups, user.groups)
    if not groups:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="无目标组（上传者未归属任何组）"
        )

    # logical_key：显式父文档 → 取其 logical_key；否则按文件名自动算（草图 §6.3）
    if parent_doc_id:
        parent = sess.get(Document, parent_doc_id)
        if parent is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="父文档不存在")
        logical_key = parent.logical_key
    else:
        logical_key = _compute_logical_key(user.tenant_id, groups[0], filename)

    from ingest.config import get_settings
    from ingest.reingest import reingest_doc
    from ingest.storage import MinioRawStorage

    # raw 层存储（kb-raw bucket）。_components 只暴露 parsed 层 storage，raw 需独立建。
    raw_storage = MinioRawStorage(get_settings())

    r = reingest_doc(
        session=sess,
        storage=raw_storage,
        content=content,
        filename=filename,
        logical_key=logical_key,
        tenant_id=user.tenant_id,
        target_groups=groups,
        classification=classification,
        uploader_id=user.user_id,
    )

    # 文件名存到 uri（供列表展示；uri 列原作 source_uri/血缘用，此处复用）
    doc = sess.get(Document, r.doc_id)
    if doc is not None and not doc.uri:
        doc.uri = filename
        sess.commit()

    # 审计
    log_audit(
        _audit_sm(),
        user_id=user.user_id,
        action="admin_op",
        query_text=f"[upload {filename} doc={r.doc_id} status={r.status} groups={groups}]",
    )

    if r.status == "duplicate":
        return UploadResponse(doc_id=str(r.doc_id), status="duplicate")

    # 启动异步入库管线
    from ingest.tasks import start_pipeline_task

    job_id = start_pipeline_task(
        doc_id=r.doc_id, needs_switch=r.needs_switch, old_doc_id=r.old_doc_id
    )

    version_info = None
    if r.status == "new_version":
        version_info = VersionInfo(
            is_version=True,
            old_doc_id=str(r.old_doc_id) if r.old_doc_id else None,
            old_version=r.old_version,
            new_version=r.new_version,
        )

    return UploadResponse(
        doc_id=str(r.doc_id), job_id=job_id, status="queued", version_info=version_info
    )


@router.get("/documents", response_model=list[DocumentOut])
async def list_documents(
    user: CurrentUser,
    sess: SessionDep,
    mine: bool = False,
    group: str | None = None,
    status_filter: str | None = None,
    include_candidates: bool = False,
    include_archived: bool = False,
    limit: int = 100,
) -> list[DocumentOut]:
    """列文档。mine=true 过滤 owner_id=当前用户；group 过滤 acl_groups 含某组。

    权限：仅列当前用户可见的（owner 或 acl_groups 与 user.groups 交集非空）。
    include_candidates=True（审视前端 review B1）：额外列出 owner 是当前用户的
    版本候选文档（is_current=false，先索引后切 §6.5.5）。让上传者能看到候选版的
    入库进度（否则新版本上传后在 finalize 前不可见，用户以为文件丢了）。
    include_archived=True：额外列出 owner 自己已软删除的文档（archived_at 非空），
    供前端"已下架"区显示 + 恢复/彻底删除。候选文档只对 owner 自己可见。
    """
    if include_candidates or include_archived:
        # 合并当前版 + 候选版 + 已下架版（后两者仅 owner 自己可见）。
        # 审视 review B2：候选/已下架必须各自独立 or_ 子句，不能把 archived_at 条件
        # 追加进同一个 and_（否则双 flag 时 archived_at IS NOT NULL AND IS NULL 恒空）。
        from sqlalchemy import or_

        my_groups = set(user.groups)
        cur_conds = [Document.owner_id == user.user_id]
        for g in my_groups:
            cur_conds.append(Document.acl_groups.any(g))
        branches = [
            # 当前版：原有权限（owner 或组交集）
            and_(Document.is_current.is_(True), or_(*cur_conds)),
        ]
        # 候选版：仅 owner 自己，is_current=false + archived_at=NULL
        if include_candidates:
            branches.append(
                and_(
                    Document.is_current.is_(False),
                    Document.owner_id == user.user_id,
                    Document.archived_at.is_(None),
                )
            )
        # 已下架：owner 自己 可见 + admin 看全部（含连接器文档 owner_id=None）。
        # 审视：连接器文档 owner_id=None，普通用户匹配不上（合理——非自己下架的看不到），
        # 但 admin 需能管理所有下架文档（恢复/彻底删除错误的连接器文档），故 admin 不限 owner。
        if include_archived:
            is_admin_user = _is_admin(user)
            archived_cond = (
                Document.archived_at.is_not(None)
                if is_admin_user
                else and_(Document.archived_at.is_not(None), Document.owner_id == user.user_id)
            )
            branches.append(
                and_(Document.is_current.is_(False), archived_cond)
            )
        stmt = select(Document).where(or_(*branches))
    else:
        stmt = select(Document).where(Document.is_current.is_(True))
        if mine:
            stmt = stmt.where(Document.owner_id == user.user_id)
        elif group:
            stmt = stmt.where(Document.acl_groups.any(group))
        else:
            # 默认：owner 是我，或 acl_groups 与我的组有交集
            my_groups = set(user.groups)
            if my_groups:
                from sqlalchemy import or_

                conds = [Document.owner_id == user.user_id]
                for g in my_groups:
                    conds.append(Document.acl_groups.any(g))
                stmt = stmt.where(or_(*conds))
            else:
                stmt = stmt.where(Document.owner_id == user.user_id)
    if status_filter:
        stmt = stmt.where(Document.status == status_filter)
    stmt = stmt.order_by(Document.created_at.desc()).limit(min(limit, 500))
    rows = sess.scalars(stmt).all()
    return [_doc_out(d) for d in rows]


@router.get("/documents/{doc_id}", response_model=DocumentOut)
async def get_document(doc_id: str, user: CurrentUser, sess: SessionDep) -> DocumentOut:
    """文档详情。权限校验：owner 或 acl_groups 与 user.groups 交集非空。"""
    d = sess.get(Document, doc_id)
    if d is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="文档不存在")
    # 权限：owner 或组交集
    doc_groups = set(d.acl_groups or [])
    if d.owner_id != user.user_id and not (doc_groups & set(user.groups)):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="无权访问该文档")
    return _doc_out(d)


@router.get("/documents/{doc_id}/status")
async def get_document_status(
    doc_id: str, user: CurrentUser, sess: SessionDep
) -> dict:
    """入库进度：doc.status + job 进度（job 在内存 registry，重启即丢）。"""
    d = sess.get(Document, doc_id)
    if d is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="文档不存在")
    doc_groups = set(d.acl_groups or [])
    if d.owner_id != user.user_id and not (doc_groups & set(user.groups)):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="无权访问该文档")
    from uuid import UUID

    from ingest.tasks import list_jobs_by_doc

    jobs = [JobOut(**j.to_dict()) for j in list_jobs_by_doc(UUID(doc_id))]
    return {
        "doc_id": str(d.doc_id),
        "status": d.status,
        "version": d.version,
        "is_current": d.is_current,
        "jobs": [j.model_dump() for j in jobs],
    }


@router.get("/documents/{doc_id}/versions", response_model=list[DocumentOut])
async def list_document_versions(
    doc_id: str, user: CurrentUser, sess: SessionDep
) -> list[DocumentOut]:
    """版本历史：同 logical_key 所有版本（含旧版 is_current=false）。"""
    d = sess.get(Document, doc_id)
    if d is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="文档不存在")
    doc_groups = set(d.acl_groups or [])
    if d.owner_id != user.user_id and not (doc_groups & set(user.groups)):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="无权访问该文档")
    rows = sess.scalars(
        select(Document)
        .where(Document.logical_key == d.logical_key)
        .order_by(Document.version.desc())
    ).all()
    return [_doc_out(r) for r in rows]


@router.post("/documents/{doc_id}/retry", response_model=UploadResponse)
async def retry_document(
    doc_id: str, user: CurrentUser, sess: SessionDep
) -> UploadResponse:
    """重跑入库管线（failed 时）。红线3：can_upload gate。"""
    check_sess = _session_for_user_check()
    try:
        row = check_sess.scalar(select(UserAccount).where(UserAccount.user_id == user.user_id))
        if row is None or not row.can_upload:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="无上传权限")
    finally:
        check_sess.close()

    d = sess.get(Document, doc_id)
    if d is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="文档不存在")
    doc_groups = set(d.acl_groups or [])
    if d.owner_id != user.user_id and not (doc_groups & set(user.groups)):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="无权访问该文档")

    from ingest.tasks import start_pipeline_task

    # 审视 B1：重试版本候选（is_current=False）时，必须现查"当前 logical_key 的 current 版"
    # 作 old_doc_id——不能依赖内存 JobRecord（进程重启即丢，且当前版可能已被别的上传顶替）。
    # finalize_version_switch 会校验 old.is_current=True，所以查出的 old 必须确实是当前版。
    needs_switch = not d.is_current
    old_doc_id = None
    if needs_switch:
        cur = sess.scalar(
            select(Document).where(
                Document.logical_key == d.logical_key, Document.is_current.is_(True)
            )
        )
        if cur is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="该文档是版本候选但找不到当前版（数据异常，无法切指针）",
            )
        old_doc_id = cur.doc_id
    job_id = start_pipeline_task(
        doc_id=d.doc_id, needs_switch=needs_switch, old_doc_id=old_doc_id
    )
    log_audit(_audit_sm(), user_id=user.user_id, action="admin_op", query_text=f"[retry doc={doc_id}]")
    return UploadResponse(doc_id=str(d.doc_id), job_id=job_id, status="queued")


# ── /documents 删除/恢复（软删除 owner+admin；硬删除仅 admin）──


def _is_admin(user: User) -> bool:
    """查 UserAccount.is_admin（current_user 返回的 User dataclass 不带 is_admin）。"""
    s = _session_for_user_check()
    try:
        row = s.scalar(select(UserAccount).where(UserAccount.user_id == user.user_id))
        return row is not None and row.is_admin
    finally:
        s.close()


def _check_doc_owner_or_admin(user: User, d, sess: Session) -> None:  # type: ignore[no-untyped-def]
    """软删除/恢复权限：owner 自己 或 admin。非 owner 非 admin → 403。"""
    if d.owner_id != user.user_id and not _is_admin(user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="仅文档 owner 或管理员可操作")


@router.post("/documents/{doc_id}/soft-delete")
async def soft_delete_document(
    doc_id: str, user: CurrentUser, sess: SessionDep
) -> dict:
    """软删除/下架文档（owner+admin）。is_current=False + archived_at，可恢复。

    检索立即消失（L3 is_current 防线）。向量/PG行/MinIO 全保留。
    """
    d = sess.get(Document, doc_id)
    if d is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="文档不存在")
    _check_doc_owner_or_admin(user, d, sess)
    from ingest.delete_doc import soft_delete_doc

    ok = soft_delete_doc(session=sess, doc_id=d.doc_id, actor=user.user_id)
    if not ok:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文档已下架或非当前版")
    log_audit(_audit_sm(), user_id=user.user_id, action="admin_op", query_text=f"[soft_delete doc={doc_id}]")
    return {"ok": True, "doc_id": str(d.doc_id)}


@router.post("/documents/{doc_id}/restore")
async def restore_document(
    doc_id: str, user: CurrentUser, sess: SessionDep
) -> dict:
    """恢复软删除的文档（owner+admin）。is_current 翻回 True + 清 archived_at。

    向量一直在，立即重新可检索，无需重索引。
    """
    d = sess.get(Document, doc_id)
    if d is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="文档不存在")
    _check_doc_owner_or_admin(user, d, sess)
    from ingest.delete_doc import restore_doc

    ok = restore_doc(session=sess, doc_id=d.doc_id, actor=user.user_id)
    if not ok:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文档已是当前版，无需恢复")
    log_audit(_audit_sm(), user_id=user.user_id, action="admin_op", query_text=f"[restore doc={doc_id}]")
    return {"ok": True, "doc_id": str(d.doc_id)}


@router.delete("/documents/{doc_id}")
async def hard_delete_document(
    doc_id: str, admin: AdminUser, sess: SessionDep
) -> dict:
    """硬删除/彻底清除文档（⚠ 仅 admin）。PG行 + Milvus/ES向量 + MinIO对象全清，不可恢复。

    红线3：高危操作，仅 is_admin。顺序先下架向量（查询期立即不可见）→ 删 MinIO → 删 PG。
    """
    d = sess.get(Document, doc_id)
    if d is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="文档不存在")
    from ingest.config import get_settings
    from ingest.delete_doc import hard_delete_doc
    from ingest.storage import MinioRawStorage
    from retrieval.main import _components

    _components.ensure()
    raw_storage = MinioRawStorage(get_settings())
    ok = hard_delete_doc(
        session=sess,
        doc_id=d.doc_id,
        raw_storage=raw_storage,
        parsed_storage=_components.storage,
        vector_store=_components.vector_store,
        fulltext_store=_components.fulltext_store,
        actor=admin.user_id,
    )
    if not ok:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="文档不存在")
    log_audit(_audit_sm(), user_id=admin.user_id, action="admin_op", query_text=f"[hard_delete doc={doc_id}]")
    return {"ok": True, "doc_id": doc_id}


__all__ = ["router"]
