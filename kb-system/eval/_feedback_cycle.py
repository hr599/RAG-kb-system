"""模拟"反馈闭环首个月度循环"（M9 §10.2 DoD：走通首个完整月度循环）。

课题/公开语料阶段**无真实用户** → 用已知 gold 的 golden 条目当"现场 badcase"，端到端跑一轮闭环：

  1. 采样：从某 golden 集抽 N 条当"被点 👎 的现场 badcase"（gold 已知 → 可回归）。
  2. 捕获：逐条 POST /chat 拿 request_id → POST /feedback(rating=-1, bad_reason)。
     —— 真实行使 /chat + /feedback + audit_log(request_id) 全链路。
  3. 评审：从 DB 读回 rating<0 的 feedback，join audit_log(request_id) 取全链路快照
     （query + retrieved_chunk_ids），确认快照可回链——这是月度评审的输入。
  4. 补 golden：把 badcase 追加到 eval/golden/_feedback_regression.jsonl（独立回归集，
     不污染 main；按 qid 去重幂等）。
  5. 回归：run_eval --gate 跑该回归集 → 门禁结果。新 badcase 从此有回归保护（"钉死一次"）。
     门禁未过 = 该 case 仍需检索调优（诚实暴露，正是闭环该surface 的）。

用法（需 8 服务栈 + app 在 :8000；连本机映射端口）：
    source .env.hostrun && uv run python -m eval._feedback_cycle --from eval/golden/_bytype/semantic.jsonl --n 3 --user u_rd
    python -m eval._feedback_cycle --skip-submit   # 跳过提交，仅评审 DB 里已有 👎 + 回归
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx
from sqlalchemy import select

from ingest.db import get_sessionmaker
from ingest.models import AuditLog, Feedback

GOLDEN_DIR = Path(__file__).parent / "golden"
REGRESSION = GOLDEN_DIR / "_feedback_regression.jsonl"


def _sample(path: Path, n: int) -> list[dict]:
    """从 golden 集取前 n 条（确定性，非随机——可复现）。"""
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
        if len(rows) >= n:
            break
    return rows


def _submit_badcase(client: httpx.Client, base_url: str, user_id: str, query: str) -> str | None:
    """POST /chat，返回 request_id（denied/refused 也有 request_id，仍可反馈）。"""
    r = client.post(f"{base_url}/chat", json={"query": query, "user_id": user_id}, timeout=120)
    r.raise_for_status()
    return r.json().get("request_id") or None


def _submit_feedback(
    client: httpx.Client, base_url: str, user_id: str, request_id: str, bad_reason: str
) -> None:
    r = client.post(
        f"{base_url}/feedback",
        json={
            "request_id": request_id,
            "user_id": user_id,
            "rating": -1,
            "bad_reason": bad_reason,
        },
        timeout=30,
    )
    r.raise_for_status()


def _collect_badcases(session) -> list[dict]:  # type: ignore[no-untyped-def]
    """月度评审输入：rating<0 的 feedback join audit_log(request_id) 取全链路快照。"""
    rows = session.execute(
        select(
            Feedback.request_id,
            Feedback.bad_reason,
            AuditLog.query_text,
            AuditLog.retrieved_chunk_ids,
        )
        .join(AuditLog, AuditLog.request_id == Feedback.request_id)
        .where(Feedback.rating < 0)
    ).all()
    return [
        {
            "request_id": str(rid),
            "bad_reason": reason,
            "query": qt,
            "retrieved_chunk_ids": [str(c) for c in (chunks or [])],
        }
        for rid, reason, qt, chunks in rows
    ]


def _append_regression(cases: list[dict]) -> int:
    """把 badcase 追加进回归集（按 qid 去重）。返回新增条数。"""
    existing_qids: set[str] = set()
    if REGRESSION.exists():
        for line in REGRESSION.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                existing_qids.add(json.loads(line).get("qid", ""))
    added = 0
    with REGRESSION.open("a", encoding="utf-8") as f:
        for c in cases:
            if c.get("qid") and c["qid"] not in existing_qids:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
                existing_qids.add(c["qid"])
                added += 1
    return added


def _run_regression(gate: bool) -> int:
    """跑 run_eval 回归集，返回退出码（0 通过 / 2 门禁失败 / 3 基础设施）。"""
    from eval.run_eval import main as run_eval_main

    argv = ["--golden", str(REGRESSION), "--k", "10"]
    if gate:
        argv.append("--gate")
    return run_eval_main(argv)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="M9 §10.2 反馈闭环月度循环（模拟一轮）")
    p.add_argument(
        "--from", dest="src", type=Path, default=GOLDEN_DIR / "_bytype" / "semantic.jsonl"
    )
    p.add_argument("--n", type=int, default=3, help="采样几条当现场 badcase")
    p.add_argument("--user", default="u_rd", help="提问身份（须能看到 --from 集对应语料）")
    p.add_argument("--base-url", default="http://localhost:8000")
    p.add_argument("--bad-reason", default="missing_info")
    p.add_argument(
        "--skip-submit", action="store_true", help="跳过 /chat+/feedback 提交，仅评审+回归"
    )
    p.add_argument("--no-gate", action="store_true", help="回归只报指标不做门禁")
    args = p.parse_args(argv)

    session_local = get_sessionmaker()

    # 1+2. 采样 + 捕获（提交 /chat → /feedback）
    cases = _sample(args.src, args.n)
    if not args.skip_submit:
        print(f"[cycle] 采样 {len(cases)} 条 badcase（from={args.src.name}, user={args.user}）")
        with httpx.Client() as client:
            for c in cases:
                rid = _submit_badcase(client, args.base_url, args.user, c["query"])
                if rid:
                    _submit_feedback(client, args.base_url, args.user, rid, args.bad_reason)
                    print(
                        f"  👎 提交：qid={c.get('qid')} request_id={rid[:8]}… «{c['query'][:36]}»"
                    )
                else:
                    print(f"  ⚠ 无 request_id（跳过反馈）：qid={c.get('qid')}")

    # 3. 评审：读回 DB 快照
    session = session_local()
    try:
        collected = _collect_badcases(session)
    finally:
        session.close()
    print(f"[cycle] 评审：DB 中 rating<0 且快照可回链的 badcase = {len(collected)} 条")
    for c in collected[:10]:
        print(
            f"  · «{(c['query'] or '')[:40]}» reason={c['bad_reason']} "
            f"snapshot_chunks={len(c['retrieved_chunk_ids'])}"
        )

    # 4. 补 golden 回归集
    added = _append_regression(cases)
    print(f"[cycle] 补 golden：{REGRESSION.name} 新增 {added} 条（累计守护）")

    # 5. 回归门禁
    print("[cycle] 回归：run_eval 跑 _feedback_regression.jsonl …")
    rc = _run_regression(gate=not args.no_gate)
    verdict = {
        0: "通过（badcase 已被检索命中，回归守住）",
        2: "门禁未过（该 case 仍需检索调优——闭环已 surface）",
        3: "基础设施不可达",
    }
    print(f"[cycle] 回归退出码={rc} → {verdict.get(rc, '其它')}")
    print("[cycle] 闭环完成：👎 → 快照捕获 → 评审 → 补 golden → 回归门禁。")
    # 循环本身走通即成功（DoD"走通首个完整月度循环"）；门禁 2（case 未修）不算循环失败。
    return 0 if rc in (0, 2) else rc


if __name__ == "__main__":
    sys.exit(main())
