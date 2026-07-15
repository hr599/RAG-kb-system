"""反馈闭环 + request_id 关联测试（M9 §10.2）。

验：/feedback 写入 feedback 行、rating 归一为符号、脏 request_id 仍记（rid=None）、
request_id 贯穿响应与 audit_log（feedback 回链快照的契约）。
复用 test_audit 的 sqlite `_Comps` 替身模式（session_local 真落库）。
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from ingest.models import AuditLog, Feedback


class _Comps:
    """最小 _components 替身：session_local 真 sqlite（feedback/audit 行真落库）。"""

    def __init__(self, engine: Engine) -> None:
        from retrieval.core import RetrieveConfig

        self.cfg = RetrieveConfig()
        self.session_local = sessionmaker(bind=engine, expire_on_commit=False, future=True)
        self.generator = None
        self.nli_judge = None
        for attr in (
            "storage",
            "embedder",
            "vector_store",
            "fulltext_store",
            "reranker",
            "checker",
        ):
            setattr(self, attr, None)
        self.hyde_generator = None

    def ensure(self) -> None:
        pass


def test_run_feedback_writes_row(sqlite_engine: Engine, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import retrieval.main as main_mod
    from retrieval.main import FeedbackRequest

    comps = _Comps(sqlite_engine)
    monkeypatch.setattr(main_mod, "_components", comps)
    rid = "a2489cbf-b88c-435f-a51b-9b89d96adbb7"
    resp = main_mod._run_feedback(
        FeedbackRequest(
            request_id=rid, user_id="u_fin", rating=-1, bad_reason="missing_info", wrong_ref_n=2
        )
    )
    assert resp.ok and resp.feedback_id is not None
    s = comps.session_local()
    try:
        rows = s.execute(select(Feedback)).scalars().all()
        assert len(rows) == 1
        r = rows[0]
        assert r.rating == -1 and r.bad_reason == "missing_info" and r.wrong_ref_n == 2
        assert str(r.request_id) == rid
    finally:
        s.close()


def test_run_feedback_rating_normalized_and_dirty_request_id(
    sqlite_engine: Engine, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    """rating 归一为符号（5→+1 / -3→-1）；脏 request_id（非 UUID）仍记、rid=None。"""
    import retrieval.main as main_mod
    from retrieval.main import FeedbackRequest

    comps = _Comps(sqlite_engine)
    monkeypatch.setattr(main_mod, "_components", comps)
    main_mod._run_feedback(FeedbackRequest(request_id="not-a-uuid", user_id="u", rating=5))
    main_mod._run_feedback(FeedbackRequest(request_id="not-a-uuid", user_id="u", rating=-3))
    s = comps.session_local()
    try:
        rows = s.execute(select(Feedback)).scalars().all()
        assert sorted(r.rating for r in rows) == [-1, 1]
        assert all(r.request_id is None for r in rows)  # 脏 request_id → 不回链但仍记
    finally:
        s.close()


def test_run_retrieve_request_id_links_audit(sqlite_engine: Engine, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """/retrieve 响应 request_id 与 audit_log.request_id 一致（feedback 回链快照的契约）。"""
    import retrieval.main as main_mod
    from retrieval.core import RetrieveResult
    from retrieval.main import RetrieveRequest

    comps = _Comps(sqlite_engine)
    monkeypatch.setattr(main_mod, "_components", comps)
    monkeypatch.setattr(
        "retrieval.core.retrieve", lambda **kw: RetrieveResult(hits=[], refused=False)
    )
    monkeypatch.setattr("authz.core.load_user", lambda session, uid: object())  # type: ignore[arg-type]

    resp = main_mod._run_retrieve(RetrieveRequest(query="季度营收", user_id="u_fin"))
    assert resp.request_id  # 非空
    s = comps.session_local()
    try:
        row = s.execute(select(AuditLog)).scalars().one()
        assert str(row.request_id) == resp.request_id  # 可回链
    finally:
        s.close()


def test_run_chat_request_id_links_audit(sqlite_engine: Engine, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """/chat（拒答路径）响应 request_id 与 audit_log 一致。"""
    import retrieval.main as main_mod
    from retrieval.core import RetrieveResult
    from retrieval.main import ChatRequest

    comps = _Comps(sqlite_engine)
    monkeypatch.setattr(main_mod, "_components", comps)
    monkeypatch.setattr(
        main_mod, "_retrieve_for_chat", lambda req, session: RetrieveResult(refused=True)
    )

    resp = main_mod._run_chat(ChatRequest(query="库中无答案", user_id="u1"))
    assert resp.denied and resp.request_id
    s = comps.session_local()
    try:
        row = s.execute(select(AuditLog)).scalars().one()
        assert str(row.request_id) == resp.request_id
    finally:
        s.close()
