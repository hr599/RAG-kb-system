"""审计写入原语测试（M5 §6.4）。

验：追加写入、6 类 action 全覆盖、非法 action fail-fast、写失败 best-effort（不反噬）、
独立 session（业务回滚不影响审计持久性）、answer_digest。
"""

from __future__ import annotations

import pytest
from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from authz.audit import AUDIT_ACTIONS, answer_digest, log_audit
from ingest.models import AuditLog


def _factory(engine: Engine):  # type: ignore[no-untyped-def]
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)


def test_answer_digest() -> None:
    d = answer_digest("晶科能源组件出货 300GW")
    assert d is not None and len(d) == 64  # sha256 hex
    assert answer_digest("") is None
    assert answer_digest(None) is None
    # 确定性
    assert answer_digest("x") == answer_digest("x")


def test_log_audit_appends_row(sqlite_engine: Engine) -> None:
    sf = _factory(sqlite_engine)
    ok = log_audit(
        sf,
        user_id="u_finance_mgr",
        action="query",
        query_text="公司主要控股参股公司情况",
        retrieved_chunk_ids=["11111111-1111-1111-1111-111111111111"],
        answer_sha256=answer_digest("答案"),
        model="chat-main",
        latency_ms=420,
        denied=False,
    )
    assert ok is True
    s = sf()
    try:
        rows = s.execute(select(AuditLog)).scalars().all()
        assert len(rows) == 1
        r = rows[0]
        assert r.user_id == "u_finance_mgr"
        assert r.action == "query"
        assert r.latency_ms == 420
        assert r.denied is False
        assert r.ts is not None  # server_default
    finally:
        s.close()


def test_log_audit_all_six_actions(sqlite_engine: Engine) -> None:
    """6 类 action 全部可写（DoD：审计覆盖 6 类 action）。"""
    sf = _factory(sqlite_engine)
    for action in sorted(AUDIT_ACTIONS):
        assert log_audit(sf, user_id="u", action=action, denied=(action == "denied")) is True
    s = sf()
    try:
        assert s.scalar(select(func.count()).select_from(AuditLog)) == 6
        actions = set(s.execute(select(AuditLog.action)).scalars().all())
        assert actions == AUDIT_ACTIONS
    finally:
        s.close()


def test_log_audit_invalid_action_raises(sqlite_engine: Engine) -> None:
    """非法 action = 编程 bug → ValueError 冒泡（不静默吞成未审计）。"""
    sf = _factory(sqlite_engine)
    with pytest.raises(ValueError, match="未知审计 action"):
        log_audit(sf, user_id="u", action="delete_everything")


def test_log_audit_write_failure_returns_false(sqlite_engine: Engine) -> None:
    """写入失败（DB 不可达）→ best-effort：返回 False、不抛（不反噬业务）。"""

    def _broken_factory():  # type: ignore[no-untyped-def]
        raise RuntimeError("模拟 DB 不可达")

    ok = log_audit(_broken_factory, user_id="u", action="query")
    assert ok is False  # 不抛异常，降级返回 False


def test_log_audit_independent_of_business_txn(sqlite_engine: Engine) -> None:
    """审计用独立 session：业务 session 回滚不影响审计行持久性（append-only 解耦）。"""
    sf = _factory(sqlite_engine)
    biz = sf()
    try:
        # 业务 session 加一条审计行后回滚（模拟业务失败）——不应影响 log_audit 的独立写入
        log_audit(sf, user_id="u", action="acl_change")
        biz.rollback()
    finally:
        biz.close()
    s = sf()
    try:
        assert s.scalar(select(func.count()).select_from(AuditLog)) == 1
    finally:
        s.close()


# ── 埋点集成：/retrieve、/chat 真写审计行（用真 sqlite session_local）────────────


class _Comps:
    """最小 _components 替身：session_local 是真 sqlite sessionmaker（审计行真落库）。"""

    def __init__(self, engine: Engine) -> None:
        from retrieval.core import RetrieveConfig

        self.cfg = RetrieveConfig()
        self.session_local = sessionmaker(bind=engine, expire_on_commit=False, future=True)
        self.generator = None
        self.nli_judge = None
        for attr in ("storage", "embedder", "vector_store", "fulltext_store", "reranker", "checker"):
            setattr(self, attr, None)
        self.hyde_generator = None

    def ensure(self) -> None:  # noqa: D401
        pass


def test_run_retrieve_emits_query_audit(sqlite_engine: Engine, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """/retrieve 正常命中 → 审计一行 action=query（含 client_ip/latency）。"""
    import retrieval.main as main_mod
    from retrieval.core import RetrieveResult
    from retrieval.main import RetrieveRequest

    comps = _Comps(sqlite_engine)
    monkeypatch.setattr(main_mod, "_components", comps)
    monkeypatch.setattr("retrieval.core.retrieve", lambda **kw: RetrieveResult(hits=[], refused=False))
    monkeypatch.setattr("authz.core.load_user", lambda session, uid: object())  # type: ignore[arg-type]

    main_mod._run_retrieve(RetrieveRequest(query="季度营收", user_id="u_fin"), "10.0.0.5")

    s = comps.session_local()
    try:
        rows = s.execute(select(AuditLog)).scalars().all()
        assert len(rows) == 1
        assert rows[0].action == "query" and rows[0].denied is False
        assert rows[0].user_id == "u_fin" and rows[0].client_ip == "10.0.0.5"
        assert rows[0].latency_ms is not None
    finally:
        s.close()


def test_run_retrieve_emits_denied_audit(sqlite_engine: Engine, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """/retrieve 拒答（refused）→ 审计 action=denied、denied=True。"""
    import retrieval.main as main_mod
    from retrieval.core import RetrieveResult
    from retrieval.main import RetrieveRequest

    comps = _Comps(sqlite_engine)
    monkeypatch.setattr(main_mod, "_components", comps)
    monkeypatch.setattr("retrieval.core.retrieve", lambda **kw: RetrieveResult(hits=[], refused=True))
    monkeypatch.setattr("authz.core.load_user", lambda session, uid: object())  # type: ignore[arg-type]

    main_mod._run_retrieve(RetrieveRequest(query="越权查询", user_id="u_rd"))

    s = comps.session_local()
    try:
        rows = s.execute(select(AuditLog)).scalars().all()
        assert len(rows) == 1 and rows[0].action == "denied" and rows[0].denied is True
    finally:
        s.close()


def test_run_chat_emits_denied_audit(sqlite_engine: Engine, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """/chat 拒答 → 审计 action=denied，answer 只留 sha256 摘要、model=chat-main。"""
    import retrieval.main as main_mod
    from retrieval.core import RetrieveResult
    from retrieval.main import ChatRequest

    comps = _Comps(sqlite_engine)
    monkeypatch.setattr(main_mod, "_components", comps)
    # 检索返回 refused → _chat_core 直接拒答，不触碰 generator（comps.generator=None 安全）
    monkeypatch.setattr(main_mod, "_retrieve_for_chat", lambda req, session: RetrieveResult(refused=True))

    resp = main_mod._run_chat(ChatRequest(query="库中无答案", user_id="u1"), "8.8.8.8")
    assert resp.denied

    s = comps.session_local()
    try:
        rows = s.execute(select(AuditLog)).scalars().all()
        assert len(rows) == 1
        r = rows[0]
        assert r.action == "denied" and r.denied is True
        assert r.model == "chat-main" and r.answer_sha256 is not None and len(r.answer_sha256) == 64
        assert r.client_ip == "8.8.8.8"
    finally:
        s.close()
