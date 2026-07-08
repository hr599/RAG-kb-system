"""SQLAlchemy engine / session 工厂。

被入库核心、ACL 赋权、连接器共用。测试通过 monkeypatch get_engine 或
传入自定义 engine 来注入 sqlite 内存库。
"""

from __future__ import annotations

from collections.abc import Iterator

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from ingest.config import Settings, get_settings

_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def get_engine(settings: Settings | None = None) -> Engine:
    """获取全局 Engine 单例（首次按 settings.database_url 创建）。"""
    global _engine
    if _engine is None:
        s = settings or get_settings()
        _engine = create_engine(s.database_url, future=True)
    return _engine


def get_sessionmaker(engine: Engine | None = None) -> sessionmaker[Session]:
    """获取全局 sessionmaker 单例。"""
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(
            bind=engine or get_engine(), expire_on_commit=False, future=True
        )
    return _SessionLocal


def reset_engine() -> None:
    """重置全局 Engine/sessionmaker（测试切库用）。"""
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None


def get_session() -> Iterator[Session]:
    """依赖注入风格的 session 生成器（yield session，自动关闭）。"""
    db = get_sessionmaker()()
    try:
        yield db
    finally:
        db.close()


__all__ = ["get_engine", "get_session", "get_sessionmaker", "reset_engine"]
