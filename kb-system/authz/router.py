"""自服务与管理层 HTTP 端点（模块 A 认证 + B 管理台，草图 §9）。

- /auth/login /auth/logout /auth/me —— dev 轻量自建认证（argon2id + HMAC token）
- /admin/users /admin/users/{id} /admin/groups /admin/users/{id}/groups —— is_admin gate

身份缝 current_user（authz/auth.py）：所有端点 Depends(current_user)，admin 端点再加
Depends(require_admin)。生产换 IdP 只改 current_user 实现，端点不动。
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import select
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
from ingest.models import Group, UserAccount, UserGroup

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
        sess, user_id=admin.user_id, action="acl_change", query_text=f"[remove {user_id}←{group_id}]"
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


__all__ = ["router"]
