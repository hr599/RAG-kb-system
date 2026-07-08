"""pytest 全局 fixture。

提供不依赖外部服务的测试基础设施：
    - sqlite 内存库（建全部表，PG 专有类型方言回退）
    - InMemoryRawStorage（MinIO mock）
    - 注入到 ingest.db 的全局 engine/sessionmaker

PG 方言正确性靠 alembic upgrade head 在真 PG 上验证（本地集成测试，不进 CI）。
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from ingest import db as db_module
from ingest.models import Base
from ingest.storage import InMemoryRawStorage


@pytest.fixture
def sqlite_engine() -> Iterator[Engine]:
    """sqlite 内存库，建全部表；测试结束销毁。"""
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def db_session(sqlite_engine: Engine) -> Iterator[Session]:
    """绑定到 sqlite 内存库的 session。"""
    SessionLocal = sessionmaker(bind=sqlite_engine, expire_on_commit=False, future=True)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def mem_storage() -> InMemoryRawStorage:
    """内存版 RawStorage（MinIO mock）。"""
    return InMemoryRawStorage()


@pytest.fixture(autouse=True)
def _reset_db_globals():
    """每个测试前后重置 ingest.db 的全局 engine/sessionmaker，避免跨用例污染。"""
    db_module.reset_engine()
    yield
    db_module.reset_engine()
