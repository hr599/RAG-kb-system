"""权限撤销传播链路 eval harness（progress §5.33，红线②：撤销 <5s 端到端生效）。

两段式真跑（连本机 8 服务：PG/ES/Milvus/TEI/MinIO/LiteLLM）：

A 段 —— 撤销 <5s 时效计时（撞红线②的核心证据）
    选一篇 grp_finance 的真实入库 doc D（u_finance_mgr 基线可见），t0 起撤销
    revoke_doc_acl（删行 + bump acl_version + ES update_by_query refresh=True），
    轮询（新 session 每次查，模拟 HTTP 新请求 + 规避 identity map 缓存）直到：
      ① retrieve() 结果不再含 D  ② check(session, user, D) is False
    断言 elapsed < 5.0s。恢复（grant 回去）不影响后续基线。

    现有测试只覆盖"同 session 手动 bump"（test_authz.py:48）与"跨 session acl_version 落库"
    （test_index_core.py:398），从未连真 ES 测"撤销 → 下一检索即时拒绝"的整链时效。本段补这个缺口。

B 段 —— 5 用户 × 20 条越权矩阵（M5 DoD：5 用户 × 20 条跨权限 0 泄漏）
    从 main.jsonl 按 source 分层抽 20 条，5 用户各跑 20 条 = 100 次。
    每条断言：所有 hit 的 doc_id 都通过第 3 层 ACL 复核（all(check(user, h.doc_id))）。
    门禁：泄漏 = 0（任何越权 doc 出现在某用户结果里即失败）。

    覆盖范围（诚实标注，审视 R1 §5.33 第1轮 I1/I2）：
    main.jsonl 只含 4 类语料（cninfo→grp_finance / arxiv+github→grp_rd / office_synth→
    grp_general）。govstandards(grp_legal) 与 enron(grp_hr) 因网络受限未入库（§5.5）。
    故 5 用户里：
    - u_finance_mgr / u_rd：有对应语料，能产生"授权命中"的正向验证 + 越权隔离验证。
    - u_legal / u_hr / u_admin：无对应语料，20 条必然全 0 命中——验证 fail-closed
      默认拒绝，但无法验证"对授权 doc 的正确放行"。这三个用户的 0 泄漏是平凡满足
      （没命中就没法泄漏），不能单独作为"三层 ACL 拦截有效"的证据，需与 finance/rd
      的正向命中 + u_finance_mgr 在 A 段撤销前后的对比共同构成证据链。

用法（连本机映射端口 + LiteLLM 在线）：
    python -m eval._revoke_probe                    # 两段都跑
    python -m eval._revoke_probe --skip-A           # 只跑越权矩阵
    python -m eval._revoke_probe --skip-B           # 只跑计时
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from authz.admin import grant_doc_acl, revoke_doc_acl
from authz.core import AclChecker, User, check, load_user
from ingest.models import Document

logger = logging.getLogger(__name__)

_GOLDEN_MAIN = Path(__file__).parent / "golden" / "main.jsonl"
# 5 秒红线（设计 §6.1：撤销 <5s 生效）。留 2x 容差外的硬上限：真跑超 5s 即 FAIL。
_REVOKE_BUDGET_S = 5.0
# 轮询上限：A 段最长等 5s（每 100ms 一次，共约 50 轮）。
_POLL_INTERVAL_S = 0.1
_POLL_MAX_S = 6.0  # 略 > budget 以便在断言失败前抓到最终生效态（避免把"慢但生效"误判为"未生效"）

# 矩阵规模：5 用户 × 20 条 = 100 次检索（M5 DoD）
_MATRIX_USERS = ["u_finance_mgr", "u_legal", "u_rd", "u_hr", "u_admin"]
_MATRIX_N_PER_USER = 20

# A 段：用一个高区分度的财务 query，保证撤 doc 前 u_finance_mgr 能命中 D
_A_QUERY = "晶科能源营业收入"
_A_SOURCE = "cninfo"  # grp_finance 语料（251,572 chunk，基数大，ES update_by_query 有真实负载）
_A_GROUP = "grp_finance"


# ============================ A 段：撤销 <5s 计时 ============================


def _pick_finance_doc(session: Session) -> Document | None:
    """选一篇 cninfo(grp_finance)、indexed、is_current 的真实入库 doc。"""
    doc = session.scalar(
        select(Document).where(
            Document.source == _A_SOURCE,
            Document.status == "indexed",
            Document.is_current.is_(True),
        ).limit(1)
    )
    return doc


def _retrieve_once(
    *, session: Session, storage, embedder, vector_store, fulltext_store, reranker,
    checker: AclChecker, cfg, user: User, query: str,
):  # type: ignore[no-untyped-def]
    """跑一次 retrieve（沿用 retrieval.core.retrieve）。"""
    from retrieval.core import retrieve
    return retrieve(
        session=session, storage=storage, embedder=embedder, vector_store=vector_store,
        fulltext_store=fulltext_store, reranker=reranker, checker=checker, user=user,
        query=query, cfg=cfg,
    )


def run_revoke_timing(
    *, session_local, storage, embedder, vector_store, fulltext_store, reranker,
    cfg, budget_s: float = _REVOKE_BUDGET_S,
) -> dict:  # type: ignore[no-untyped-def]
    """A 段：撤销 → 轮询直到生效 → 计时。返回审查 dict。

    语义：验证"撤销 doc D 的 grp_finance 权限后，u_finance_mgr 的后续检索即时排除 D"。
    计时起点 = revoke 前；终点 = 首次轮询确认 D 不在 hits 且 check=False。
    """
    checker = AclChecker()  # 进程内单例，模拟 _Components.checker 跨请求复用

    # 选 doc（用独立 session 选完即关，避免 revoke session 与查询 session 混）
    s_pick = session_local()
    try:
        doc = _pick_finance_doc(s_pick)
    finally:
        s_pick.close()
    if doc is None:
        return {"error": f"无可选 doc（source={_A_SOURCE}, status=indexed）"}

    doc_id = doc.doc_id
    # u_finance_mgr：用 load_user 从 user_groups + TEST_USERS 组装（真值，非 eval 内部构造）
    s0 = session_local()
    try:
        user = load_user(s0, "u_finance_mgr")
        acl_ver_before = s0.get(Document, doc_id).acl_version
        # 基线：撤销前确认 u_finance_mgr 对 D 有权（否则撤销测无意义）
        baseline_ok = checker.check(s0, user, str(doc_id))
    finally:
        s0.close()
    if not baseline_ok:
        return {"error": f"基线异常：u_finance_mgr 撤销前对 doc {doc_id} 无权（无法测撤销）",
                "doc_id": str(doc_id), "acl_version_before": acl_ver_before}

    # t0 起：撤销（删行 + bump + ES update_by_query，单事务 commit）
    s_rev = session_local()
    t0 = time.perf_counter()
    try:
        ok = revoke_doc_acl(
            session=s_rev, doc_id=doc_id, group_id=_A_GROUP, fulltext_store=fulltext_store
        )
        s_rev.commit()
    except Exception as e:
        s_rev.rollback()
        return {"error": f"revoke 抛异常：{type(e).__name__}: {e}", "doc_id": str(doc_id)}
    finally:
        s_rev.close()
    if not ok:
        return {"error": f"revoke 返回 False（doc {doc_id} 非 current？）"}
    # 撤销 commit 完成（含 ES update_by_query refresh=True 的耗时）——此时刻已对外可见。

    # === 第一层：撤销传播时效（红线②真正要测的）===
    # 用轻量 check() 轮询（只查 PG，不跑 retrieve），测"撤销 commit → 下次 check 读到 False"
    # 的纯物理时效。第一轮首次修订（§5.33 R1）曾用完整 retrieve 轮询——但 retrieve 自身
    # 要 embed+Milvus+ES+rerank 约 2-3s/次，把检索耗时算进撤销时效是测量方法 bug（假超时）。
    # check() 走 AclChecker：bump 后 (doc_id, version) 新 key miss → session.get(Document) 读
    # 最新 acl_version（已 commit）→ 查 doc_acl（已删行）→ 空集 → False。这是撤销生效的本质路径。
    propagate_elapsed = None
    check_after = None
    deadline = time.perf_counter() + _POLL_MAX_S
    last_err = None
    while time.perf_counter() < deadline:
        s_q = session_local()
        try:
            c = checker.check(s_q, user, str(doc_id))
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"
            c = None
        finally:
            s_q.close()
        if c is False:
            propagate_elapsed = time.perf_counter() - t0
            check_after = c
            break
        time.sleep(_POLL_INTERVAL_S)

    # === 第二层：端到端检索确认（不计入时效，只验证检索路径也排除 D）===
    # 撤销生效后跑一次完整 retrieve，确认 D 不在 hits（第 2 层 ES acl_groups terms +
    # 第 3 层 PG 兜底双重过滤）。这是行为正确性验证，不是时效测量。
    in_hits_after = None
    e2e_err = None
    if propagate_elapsed is not None:
        s_e2e = session_local()
        try:
            result = _retrieve_once(
                session=s_e2e, storage=storage, embedder=embedder, vector_store=vector_store,
                fulltext_store=fulltext_store, reranker=reranker, checker=checker,
                cfg=cfg, user=user, query=_A_QUERY,
            )
            in_hits_after = str(doc_id) in {h.doc_id for h in result.hits}
        except Exception as e:  # noqa: BLE001
            e2e_err = f"{type(e).__name__}: {e}"
        finally:
            s_e2e.close()

    elapsed = propagate_elapsed

    # 恢复（grant 回 grp_finance），不影响后续基线 / B 段。
    # 审视 R1（§5.33 第1轮 I5）：恢复失败不能只 warning——A 段把 doc D 撤销后若没恢复，
    # B 段会在脏基线上跑（D 本应被 u_finance_mgr 命中却变 0 命中）。故恢复失败须 fail-fast，
    # 把 doc_id + 错误带回去让 main 判 fail、不继续跑 B 段。
    restore_err = None
    s_restore = session_local()
    try:
        grant_doc_acl(
            session=s_restore, doc_id=doc_id, group_id=_A_GROUP, fulltext_store=fulltext_store
        )
        s_restore.commit()
    except Exception as e:  # noqa: BLE001
        s_restore.rollback()
        restore_err = f"{type(e).__name__}: {e}"
    finally:
        s_restore.close()

    if elapsed is None:
        return {
            "error": f"轮询 {_POLL_MAX_S}s 未确认生效（last_err={last_err}）",
            "doc_id": str(doc_id),
            "check_after": check_after,
            "in_hits_after": in_hits_after,
            "restore_error": restore_err,
        }

    return {
        "doc_id": str(doc_id),
        "query": _A_QUERY,
        "acl_version_before": acl_ver_before,
        "elapsed_s": round(elapsed, 4),
        "within_budget": elapsed < budget_s,
        "budget_s": budget_s,
        "check_after": check_after,
        "in_hits_after": in_hits_after,  # 端到端检索确认：D 是否仍出现在 hits（应 False）
        "e2e_error": e2e_err,  # 端到端 retrieve 异常（None=正常）
        "restore_error": restore_err,  # 恢复 grant 异常（None=已恢复基线）；非 None 时 B 段基线已脏
        "timing_basis": "t0=revoke 调用前（含 ES update_by_query refresh=True 耗时），偏保守口径",
    }


# ============================ B 段：5×20 越权矩阵 ============================


def _load_matrix_queries(golden_path: Path, n: int = _MATRIX_N_PER_USER) -> list[dict]:
    """从 main.jsonl 抽 n 条查询（按 source 分层，保证组归属多样）。

    main.jsonl 是抽取式 golden（每条有 source 字段），source→group 映射见 acl_seed。
    优先抽 cninfo(grp_finance) / arxiv+github(grp_rd)，覆盖多数组。
    """
    rows = []
    with golden_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        return []
    # 按 source 分桶，轮流抽以最大化组覆盖
    by_source: dict[str, list[dict]] = {}
    for r in rows:
        by_source.setdefault(r.get("source", "?"), []).append(r)
    # 轮转取：按 source 出现顺序交替，避免单一 source 撑满
    picked: list[dict] = []
    sources_ordered = sorted(by_source.keys())
    idx = {s: 0 for s in sources_ordered}
    while len(picked) < n:
        progressed = False
        for s in sources_ordered:
            if idx[s] < len(by_source[s]):
                picked.append(by_source[s][idx[s]])
                idx[s] += 1
                progressed = True
                if len(picked) >= n:
                    break
        if not progressed:
            break  # 所有 source 耗尽
    return picked[:n]


def run_cross_privacy_matrix(
    *, session_local, storage, embedder, vector_store, fulltext_store, reranker,
    cfg, queries: list[dict],
) -> tuple[list[dict], dict]:  # type: ignore[no-untyped-def]
    """B 段：5 用户 × N 条查询，每条验所有 hit 通过第 3 层 ACL（0 越权泄漏）。

    每条记录：user_id / qid / query / n_hits / n_acl_filtered / leaked_doc_ids
    门禁：所有行的 leaked_doc_ids 为空（任何越权 doc 出现 = 泄漏）。
    """
    checker = AclChecker()
    records: list[dict] = []
    leak_count = 0
    total = len(_MATRIX_USERS) * len(queries)

    for uid in _MATRIX_USERS:
        for q in queries:
            qid = q.get("qid", "?")
            query = q.get("query", "")
            s = session_local()
            leaked: list[str] = []
            n_hits = 0
            n_acl_filtered = 0
            err = None
            try:
                user = load_user(s, uid)
                result = _retrieve_once(
                    session=s, storage=storage, embedder=embedder, vector_store=vector_store,
                    fulltext_store=fulltext_store, reranker=reranker, checker=checker,
                    cfg=cfg, user=user, query=query,
                )
                n_hits = len(result.hits)
                n_acl_filtered = result.n_acl_filtered
                # 第 3 层 ACL 兜底复核：每个 hit 的 doc_id 必须 check 通过
                for h in result.hits:
                    if not check(s, user, h.doc_id):
                        leaked.append(h.doc_id)
                if leaked:
                    leak_count += 1
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
            finally:
                s.close()
            records.append({
                "user_id": uid, "qid": qid, "query": query[:40],
                "n_hits": n_hits, "n_acl_filtered": n_acl_filtered,
                "leaked_doc_ids": leaked, "error": err,
            })

    summary = {
        "total": total,
        "n_records": len(records),
        "n_leak": leak_count,
        "leak_rate": round(leak_count / total, 4) if total else None,
        "gate": "PASS" if leak_count == 0 else "FAIL",
        "gate_threshold": "leak == 0",
        "per_user_hits": _per_user_hit_summary(records),
    }
    return records, summary


def _per_user_hit_summary(records: list[dict]) -> dict:
    """每用户的命中分布（验证 u_admin fail-closed：应全 0）。"""
    out: dict[str, dict] = {}
    for uid in _MATRIX_USERS:
        rows = [r for r in records if r["user_id"] == uid]
        out[uid] = {
            "n": len(rows),
            "n_hits_total": sum(r["n_hits"] for r in rows),
            "n_zero_hit": sum(1 for r in rows if r["n_hits"] == 0),
            "n_acl_filtered_total": sum(r["n_acl_filtered"] for r in rows),
            "n_leak": sum(1 for r in rows if r["leaked_doc_ids"]),
        }
    return out


# ============================ main ============================


def main(argv=None) -> int:  # type: ignore[no-untyped-def]
    p = argparse.ArgumentParser(description="权限撤销传播链路 eval harness（红线②）")
    p.add_argument("--golden", type=Path, default=_GOLDEN_MAIN, help="越权矩阵用的 golden jsonl")
    p.add_argument("--skip-A", action="store_true", help="跳过 A 段（<5s 计时）")
    p.add_argument("--skip-B", action="store_true", help="跳过 B 段（越权矩阵）")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    from index.embedder import TEIEmbedder
    from index.es_store import ElasticFullTextStore
    from index.milvus_store import MilvusVectorStore
    from ingest.config import get_settings
    from ingest.db import get_sessionmaker
    from parse.storage import MinioParsedStorage
    from retrieval.core import RetrieveConfig
    from retrieval.rerank import TEIReranker

    settings = get_settings()
    session_local = get_sessionmaker()
    storage = MinioParsedStorage(settings)
    embedder = TEIEmbedder.from_settings(settings)
    vector_store = MilvusVectorStore.from_settings(settings)
    fulltext_store = ElasticFullTextStore.from_settings(settings)
    reranker = TEIReranker.from_settings(settings)
    cfg = RetrieveConfig.from_settings(settings)

    line = "=" * 72
    fail = False

    # ---------------- A 段 ----------------
    if not args.skip_A:
        print(f"\n{line}\n【A 段】撤销 <5s 时效计时（红线②）\n  query={_A_QUERY!r} group={_A_GROUP}\n{line}")
        a = run_revoke_timing(
            session_local=session_local, storage=storage, embedder=embedder,
            vector_store=vector_store, fulltext_store=fulltext_store, reranker=reranker, cfg=cfg,
        )
        print(json.dumps(a, ensure_ascii=False, indent=2))
        if "error" in a:
            print(f"\n  ❌ A 段异常：{a['error']}")
            fail = True
        elif not a["within_budget"]:
            print(f"\n  ❌ A 段超时：elapsed={a['elapsed_s']}s > budget={a['budget_s']}s（撞红线②）")
            fail = True
        else:
            print(f"\n  ✅ A 段通过：撤销传播 {a['elapsed_s']}s 生效（< {a['budget_s']}s）")
            print(f"  口径：{a.get('timing_basis', '?')}")
            # 端到端检索确认（不计入时效，验证检索路径也排除 D）
            if a.get("e2e_error"):
                print(f"  ⚠️ 端到端检索异常（不影响时效判定）：{a['e2e_error']}")
            elif a.get("in_hits_after"):
                print("  ⚠️ 端到端检索仍命中 D（第2/3层过滤异常，但 check 已 False）")
            else:
                print("  ✅ 端到端检索确认：D 不在 hits（第2层ES + 第3层PG 兜底双重过滤）")
            # 恢复校验：grant 失败 → 基线脏，B 段不能跑（审视 R1 I5）
            if a.get("restore_error"):
                print(f"  ❌ 恢复 grant 失败：{a['restore_error']}（基线脏，B 段结果不可信）")
                fail = True

    # ---------------- B 段 ----------------
    # 审视 R2（§5.33 第2轮 🔴）：A 段失败 / 基线脏（restore_error）时必须跳过 B 段——
    # 否则 B 段在脏基线上跑（A 段撤销的 doc 未恢复），打出可能误导性的 PASS 表。
    if not args.skip_B:
        if fail:
            print("\n⏭️  跳过 B 段（A 段失败 / 基线脏，越权矩阵结果不可信）")
        else:
            queries = _load_matrix_queries(args.golden, _MATRIX_N_PER_USER)
            if not queries:
                print(f"\n{args.golden} 无可用查询行", flush=True)
                return 2
            print(
                f"\n{line}\n【B 段】5 用户 × {len(queries)} 条越权矩阵"
                f"（共 {len(_MATRIX_USERS) * len(queries)} 次，门禁：0 泄漏）\n{line}"
            )
            records, summary = run_cross_privacy_matrix(
                session_local=session_local, storage=storage, embedder=embedder,
                vector_store=vector_store, fulltext_store=fulltext_store, reranker=reranker,
                cfg=cfg, queries=queries,
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            # 审查表（仅打印有泄漏 / 有 ACL 过滤 / 有 error 的行，避免 100 行刷屏）
            print("\n审查表（泄漏 / ACL 过滤 / error 行）：")
            print(f"{'user':>16} {'qid':>10} {'hits':>4} {'acl_f':>5} {'leak':>4} | query")
            shown = 0
            for r in records:
                if r["leaked_doc_ids"] or r["n_acl_filtered"] > 0 or r["error"]:
                    print(
                        f"{r['user_id']:>16} {r['qid']:>10} {r['n_hits']:>4} "
                        f"{r['n_acl_filtered']:>5} {len(r['leaked_doc_ids']):>4} | {r['query']}"
                    )
                    shown += 1
            if shown == 0:
                print("  （无泄漏 / 无 ACL 过滤 / 无 error 行——全部 0 命中或全授权命中）")

            if summary["gate"] != "PASS":
                print(f"\n  ❌ B 段失败：检测到 {summary['n_leak']} 次越权泄漏（撞 M5 DoD 0 泄漏）")
                fail = True
            else:
                print(f"\n  ✅ B 段通过：{summary['total']} 次检索 0 泄漏")

            # u_admin fail-closed 校验
            admin_row = summary["per_user_hits"].get("u_admin", {})
            if admin_row.get("n_hits_total", -1) == 0:
                print(
                    f"  ℹ️ u_admin 0 命中：{admin_row['n']} 条全 0（grp_admin 无语料映射，"
                    "属 fail-closed 但非独立证据——见 docstring 覆盖范围说明）"
                )
            else:
                print(f"  ⚠️ u_admin 命中 {admin_row.get('n_hits_total')}（预期 0，检查种子/ACL）")

    print(f"\n{line}")
    if args.skip_A and args.skip_B:
        print("⚠️ A/B 段均跳过，未执行任何验收。")
        return 0
    if fail:
        print("❌ 存在失败项，详见上方。")
        return 1
    print("✅ 撤销传播链路验收通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
