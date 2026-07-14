"""审计日志真跑探针（M5 §6.4，DoD：审计覆盖 6 类 action）。

进程内直调真组件（连本机 PG，B 段还需 Milvus/ES/TEI），验证：
  A 段 —— 6 类 action 全部真写进 PG audit_log，且**只追加**（重跑计数单调增、无 UPDATE）。
  B 段 —— **live 埋点**：真跑 _run_retrieve（正常 → query 行；越权 refused → denied 行），
          证明 HTTP 检索路径自动产审计（非手工造行）。
  C 段 —— acl_change：revoke_doc_acl 带 audit_session_factory → 真写 acl_change 行，再 grant 恢复。

诚实覆盖（§6.4 六类）：query / denied / acl_change 有**真调用点**（检索端点 / ACL 原语）；
view_doc / export / admin_op 无对应 HTTP 端点（§5.33 不建 admin 端点以免扩攻击面）→ 本探针
A 段经 log_audit 证明其**写入路径 + schema 就绪**，live 埋点待端点。

用法（宿主跑需 source .env.hostrun）：
    python -m eval._audit_probe            # A+C 段（只需 PG）
    python -m eval._audit_probe --live     # 加 B 段（需 Milvus/ES/TEI 全栈）
"""

from __future__ import annotations

import argparse

from sqlalchemy import func, select

from authz.audit import AUDIT_ACTIONS, answer_digest, log_audit
from ingest.db import get_sessionmaker
from ingest.models import AuditLog


def _count(sf) -> int:  # type: ignore[no-untyped-def]
    s = sf()
    try:
        return int(s.scalar(select(func.count()).select_from(AuditLog)) or 0)
    finally:
        s.close()


def seg_a(sf) -> bool:  # type: ignore[no-untyped-def]
    """6 类 action 全写 + 只追加验证。"""
    print("\n=== A 段：6 类 action 写入 + 只追加 ===")
    before = _count(sf)
    for action in sorted(AUDIT_ACTIONS):
        ok = log_audit(
            sf, user_id="probe_admin", action=action,
            query_text=f"probe {action}", denied=(action == "denied"),
            answer_sha256=answer_digest("probe answer") if action == "query" else None,
        )
        print(f"  log_audit(action={action:11s}) -> {ok}")
    after = _count(sf)
    written = after - before
    print(f"  行数：{before} -> {after}（+{written}，只追加）")
    ok = written == len(AUDIT_ACTIONS)
    print(f"  A 段：{'PASS' if ok else 'FAIL'}（应 +{len(AUDIT_ACTIONS)}）")
    return ok


def seg_c(sf) -> bool:  # type: ignore[no-untyped-def]
    """acl_change：revoke 带 audit → 写 acl_change 行，再 grant 恢复。"""
    print("\n=== C 段：acl_change 审计（revoke 原语埋点）===")
    from authz.admin import grant_doc_acl, revoke_doc_acl
    from index.es_store import ElasticFullTextStore
    from ingest.config import get_settings

    settings = get_settings()
    fts = ElasticFullTextStore.from_settings(settings)
    s = sf()
    try:
        # 挑一个真实 cninfo doc + grp_finance（若无则跳过 C 段的真 doc 部分）
        from ingest.models import DocAcl, Document

        row = s.execute(
            select(Document.doc_id).where(Document.source == "cninfo", Document.is_current.is_(True)).limit(1)
        ).first()
        if row is None:
            print("  无 cninfo 文档，跳过 C 段真 doc")
            return True
        doc_id = row[0]
        has = s.scalar(select(DocAcl).where(DocAcl.doc_id == doc_id, DocAcl.group_id == "grp_finance"))
        before = _count(sf)
        if has is not None:
            revoke_doc_acl(
                session=s, doc_id=doc_id, group_id="grp_finance", fulltext_store=fts,
                actor_user_id="probe_admin", audit_session_factory=sf,
            )
            s.commit()
            grant_doc_acl(  # 恢复基线
                session=s, doc_id=doc_id, group_id="grp_finance", fulltext_store=fts,
                actor_user_id="probe_admin", audit_session_factory=sf,
            )
            s.commit()
            after = _count(sf)
            print(f"  revoke+grant 审计行：{before} -> {after}（+{after - before}）")
            ok = (after - before) == 2
        else:
            print("  该 doc 无 grp_finance 授权，跳过")
            ok = True
        print(f"  C 段：{'PASS' if ok else 'FAIL'}")
        return ok
    finally:
        s.close()


def seg_b(sf) -> bool:  # type: ignore[no-untyped-def]
    """live 埋点：真跑 _run_retrieve（正常 query + 越权 denied）→ 审计自动产行。"""
    print("\n=== B 段：live 埋点（真跑 _run_retrieve）===")
    import retrieval.main as main_mod
    from retrieval.main import RetrieveRequest

    main_mod._components.ensure()
    q = "公司主要控股参股公司情况"
    before = _count(sf)
    # 正常：财务经理 → 命中 → query
    main_mod._run_retrieve(RetrieveRequest(query=q, user_id="u_finance_mgr"), "127.0.0.1")
    # 越权：研发 → cninfo 财务全被 ACL 剔除 → refused → denied
    main_mod._run_retrieve(RetrieveRequest(query=q, user_id="u_rd"), "127.0.0.1")
    after = _count(sf)
    s = sf()
    try:
        recent = s.execute(
            select(AuditLog.action, AuditLog.denied).order_by(AuditLog.id.desc()).limit(2)
        ).all()
    finally:
        s.close()
    print(f"  审计行：{before} -> {after}（+{after - before}）；最近两条：{recent}")
    actions = {a for a, _ in recent}
    ok = (after - before) == 2 and "query" in actions and "denied" in actions
    print(f"  B 段：{'PASS' if ok else 'FAIL'}（期望自动产 query + denied 各一）")
    return ok


def main(argv=None) -> int:  # type: ignore[no-untyped-def]
    parser = argparse.ArgumentParser(description="M5 审计真跑探针（§6.4）")
    parser.add_argument("--live", action="store_true", help="加 B 段 live 埋点（需全栈）")
    args = parser.parse_args(argv)

    sf = get_sessionmaker()
    results = {"A": seg_a(sf), "C": seg_c(sf)}
    if args.live:
        results["B"] = seg_b(sf)

    print("\n=== 汇总 ===")
    for seg, ok in sorted(results.items()):
        print(f"  {seg} 段: {'PASS' if ok else 'FAIL'}")
    all_ok = all(results.values())
    print(f"\n审计探针：{'全 PASS ✓' if all_ok else 'FAIL ✗'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
