"""dev 轻量自建认证（自服务与管理层 §3.4）。

不上 Keycloak（16G 本 OOM 风险）。提供：
  - argon2id 密码哈希/校验（hash_password / verify_password）
  - HMAC-SHA256 签名的 session token（issue_token / verify_token）——无状态，密钥从 env
  - FastAPI 依赖 current_user(request) -> User —— 唯一身份缝（草图 §3.2）

生产换 Keycloak/IdP 时，只替换 current_user 的实现（验 OIDC JWT 而非自签 token），
端点签名与 authz 内核不动。token 不进日志（密钥零落盘）。
"""

from __future__ import annotations

import hmac
import json
import logging
from base64 import urlsafe_b64decode, urlsafe_b64encode
from hashlib import sha256
from time import time

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import HTTPException, Request, status
from sqlalchemy import select

logger = logging.getLogger(__name__)

_ph = PasswordHasher()


def hash_password(plain: str) -> str:
    """argon2id 哈希（含随机盐）。"""
    return _ph.hash(plain)


def verify_password(plain: str, stored_hash: str) -> bool:
    """校验明文 vs argon2id 哈希。"""
    try:
        return _ph.verify(stored_hash, plain)
    except VerifyMismatchError:
        return False
    except Exception:  # noqa: BLE001 — 坏 hash 视为校验失败，不泄漏细节
        logger.warning("密码哈希校验异常（视为失败）")
        return False


def _secret() -> bytes:
    from ingest.config import get_settings

    return get_settings().session_secret.encode("utf-8")


def _ttl() -> int:
    from ingest.config import get_settings

    return get_settings().session_ttl_sec


def issue_token(user_id: str) -> str:
    """签发 session token：b64(payload).b64(hmac)。payload={sub, exp}。

    无状态——服务端不存 session 表，验签靠 HMAC。exp 到期作废。
    """
    payload = {"sub": user_id, "exp": int(time()) + _ttl()}
    body = urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).rstrip(b"=")
    sig = hmac.new(_secret(), body, sha256).digest()
    return body.decode("ascii") + "." + urlsafe_b64encode(sig).rstrip(b"=").decode("ascii")


class TokenError(Exception):
    """token 无效/过期。"""


def verify_token(token: str) -> str:
    """验签 + 验过期，返回 user_id。失败抛 TokenError。"""
    try:
        body_b64, sig_b64 = token.split(".", 1)
        # 签发时 HMAC 的输入是 b64 body（strip 了 =），验签用同样的 b64 字节串
        body_bytes = body_b64.encode("ascii")
        sig = urlsafe_b64decode(sig_b64 + "==")
        body = urlsafe_b64decode(body_b64 + "==")
    except (ValueError, IndexError):
        raise TokenError("token 格式错") from None
    expected = hmac.new(_secret(), body_bytes, sha256).digest()
    if not hmac.compare_digest(sig, expected):
        raise TokenError("token 签名不匹配")
    try:
        payload = json.loads(body)
        user_id = payload["sub"]
        exp = payload["exp"]
    except (KeyError, ValueError):
        raise TokenError("token payload 错") from None
    if int(time()) > exp:
        raise TokenError("token 已过期")
    return user_id


def _extract_token(request: Request) -> str | None:
    """从 Authorization: Bearer <token> 头取 token。无则 None。"""
    auth = request.headers.get("authorization") or request.headers.get("Authorization")
    if not auth:
        return None
    parts = auth.split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


async def current_user(request: Request):  # type: ignore[no-untyped-def]
    """FastAPI 依赖：从请求取身份 → load_user → User。

    优先级（草图 §3.2）：
      1. Authorization: Bearer <token>（真登录态）——验签 → user_id → load_user
      2. body/query 的 user_id（fallback）——向后兼容 eval/_demo.py 等脚本与未迁移路径。
         dev 下容忍；prod（APP_ENV!=dev）必须带 token。

    返回 authz.core.User。未认证抛 401（prod）或在 dev 下回退。
    """
    from authz.core import load_user

    # 1. token 路径
    token = _extract_token(request)
    if token:
        try:
            user_id = verify_token(token)
        except TokenError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail="token 无效或过期"
            ) from None
        session = _session()
        try:
            # 审视 I4：停用账户的 token 也要即时失效（红线2 用户侧撤销）。
            # 无状态 token 无吊销列表，故每次 current_user 查一次 disabled。
            from ingest.models import UserAccount

            row = session.scalar(select(UserAccount).where(UserAccount.user_id == user_id))
            if row is not None and row.disabled:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN, detail="账户已停用"
                ) from None
            return load_user(session, user_id)
        finally:
            session.close()

    # 2. fallback：body user_id（兼容现有 eval/_demo.py + 前端未升级路径）
    #    读 body 是 async 的，且只能读一次——这里只在无 token 时尝试。
    from ingest.config import get_settings

    if get_settings().app_env == "dev":
        try:
            body = await request.json()
            user_id = body.get("user_id") if isinstance(body, dict) else None
        except Exception:  # noqa: BLE001 — 非 JSON body / 读失败
            user_id = None
        if user_id:
            session = _session()
            try:
                return load_user(session, str(user_id))
            finally:
                session.close()

    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="未认证（需登录）")


def _session():  # type: ignore[no-untyped-def]
    """惰性取 PG session（避免顶层 import 触发组件初始化）。"""
    from ingest.db import get_sessionmaker

    return get_sessionmaker()()


async def require_admin(request: Request):  # type: ignore[no-untyped-def]
    """FastAPI 依赖：要求当前用户 is_admin。挂在 /admin/* 端点。"""
    user = await current_user(request)
    # is_admin 不在 User dataclass（检索主体）里——查 users 表确认
    from ingest.models import UserAccount

    session = _session()
    try:
        row = session.scalar(select(UserAccount).where(UserAccount.user_id == user.user_id))
        if row is None or not row.is_admin:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="需要管理员权限")
        if row.disabled:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="账户已停用")
    finally:
        session.close()
    return user


__all__ = [
    "TokenError",
    "current_user",
    "hash_password",
    "issue_token",
    "require_admin",
    "verify_password",
    "verify_token",
]
