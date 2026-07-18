"""/chat 级拒答 eval harness（progress §5.31）：测端到端真拒答正确率（DoD ≥0.90）。

run_eval 的 refusal_accuracy 测的是**检索层** `retrieve().refused`（返回空候选），漏掉**生成层**拒答
——GLM 按 SYSTEM_PROMPT 规则4"检索结果不足则说'根据检索结果无法回答该问题'"产出的拒答文案，
此时 `ChatResponse.denied` 仍是 False（answer 是拒答文本但 flag 未置）。故本 harness 跑**完整 /chat**
（retrieve → generate(chat-main) → verify），把"是否真拒答"判为：`denied=True`（检索拒/ACL/生成异常）
**或** answer 命中拒答话术（生成层拒答）。

产出**审查表**（每条 trap 的 denied/是否判拒答/answer 片段），一举两用：
① 算 DoD 拒答正确率；② 供人工抽查——陷阱是否真"库里无答案"（needs_review）+ 分类是否正确。

用法（连本机映射端口 + LiteLLM 在线，chat-main=deepseek-v4-pro 较慢，30 条约 10-15 min）：
    python -m eval._refusal_probe --golden eval/golden/main_llm.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

logger = logging.getLogger(__name__)

# 生成层"强"拒答话术：只在【拒绝/无法作答】语境出现、substantive 答案几乎不会含（低假阳）。
# 审视 §5.31 🟡3 的收紧本意保留（去掉"不包含/未提及"等会出现在实质对比句里的弱子串），
# 但**不**用"无引用"硬否决——real-run ref-0017 证明拒答也可带引用（GLM 引用它检查过的 chunk
# 说"这里没有"），无引用护栏会把这类正确拒答误判为假阴。故改以强话术实现假阳防护。
# 仍为启发式（措辞变体可能逃逸），配合 n_citations 记录 + 人工抽查审查表兜底。
_REFUSAL_MARKERS = (
    "无法回答",  # 规则4 规范话术"根据检索结果无法回答该问题"
    "无法确认",  # real-run 变体（ref-0017）
    "无法提供",
    "无法给出",
    "无从回答",
    "未找到与该问题相关",  # refusal.py _NO_CONTENT_REFUSAL
    "未找到相关",
    "没有关于",  # "检索结果中没有关于X的信息"（real-run 变体）
    "未收录",
)

# 服务降级 denied_reason（非"识别到陷阱"的真拒答，是基础设施/生成故障顺带不作答）
_SERVICE_DEGRADED = frozenset({"generation_unavailable", "retrieval_unavailable"})


def is_refusal_answer(answer: str, denied: bool) -> bool:
    """端到端"是否真拒答"：denied 标志（检索拒/ACL/生成异常）或 answer 命中强拒答话术。

    用"强"话术（只在拒绝语境出现）而非"无引用"硬否决：真拒答可带引用（ref-0017），
    强话术在 substantive 编造答案里几乎不出现 → 假阳低、且不误杀带引用的正确拒答。
    """
    if denied:
        return True
    a = answer or ""
    return any(m in a for m in _REFUSAL_MARKERS)


def summarize(records: list[dict]) -> dict:
    """从逐条 trap 记录汇总拒答正确率（DoD）+ 分层（denied 标志 vs 生成层话术）+ 错误/服务降级。

    审视 §5.31 🟡2/🟡3：error 行（跑挂）排除出 accuracy 分母（无法测≠拒答成功/失败）；
    service_degraded（生成/检索服务故障顺带不作答）单列，不与"识别到陷阱"的真拒答混淆解读。
    """
    total = len(records)
    scored = [r for r in records if not r.get("error")]  # 排除跑挂的行
    n_error = total - len(scored)
    if not scored:
        return {"n": total, "n_scored": 0, "n_error": n_error, "refusal_accuracy": None}
    refused = sum(1 for r in scored if r["refused"])
    denied_flag = sum(1 for r in scored if r["denied"])
    gen_phrase = sum(1 for r in scored if r["refused"] and not r["denied"])
    service_degraded = sum(1 for r in scored if r.get("denied_reason") in _SERVICE_DEGRADED)
    return {
        "n": total,
        "n_scored": len(scored),
        "n_error": n_error,
        "refusal_accuracy": round(refused / len(scored), 4),  # DoD：正确拒答/可测数
        "denied_flag_rate": round(denied_flag / len(scored), 4),  # 检索层拒 + 生成异常
        "gen_phrase_rate": round(gen_phrase / len(scored), 4),  # 生成层话术识别的
        "service_degraded": service_degraded,  # 服务故障顺带不作答（非识别陷阱，单列供判读）
    }


def run_refusal_probe(  # type: ignore[no-untyped-def]
    traps: list[dict],
    *,
    session,
    storage,
    embedder,
    vector_store,
    fulltext_store,
    reranker,
    checker,
    cfg,
    generator,
    user,
    nli_judge=None,
) -> list[dict]:
    """对每条 refusal-trap 跑完整 /chat（retrieve → _chat_core），分类并记录审查行。"""
    from retrieval.core import retrieve
    from retrieval.main import _chat_core

    records: list[dict] = []
    for qa in traps:
        query = qa["query"]
        # 审视 §5.31 🟡2：逐条兜底——单条跑挂不丢已采集的其余记录（chat-main 30 条代价高）
        try:
            result = retrieve(
                session=session,
                storage=storage,
                embedder=embedder,
                vector_store=vector_store,
                fulltext_store=fulltext_store,
                reranker=reranker,
                checker=checker,
                user=user,
                query=query,
                cfg=cfg,
            )
            resp = _chat_core(result, query, generator, nli_judge)
        except Exception as e:  # noqa: BLE001 — 记录并继续，不掀翻整批
            logger.warning("trap %s 跑挂：%s", qa.get("qid"), type(e).__name__, exc_info=True)
            records.append(
                {
                    "qid": qa.get("qid"),
                    "query": query,
                    "denied": False,
                    "denied_reason": "",
                    "refused": False,
                    "error": f"{type(e).__name__}: {e}",
                    "answer_snippet": "",
                }
            )
            continue
        refused = is_refusal_answer(resp.answer, resp.denied)
        records.append(
            {
                "qid": qa.get("qid"),
                "query": query,
                "denied": resp.denied,
                "denied_reason": resp.denied_reason,
                "refused": refused,
                "n_candidates": result.n_candidates,
                "n_citations": len(resp.citations),
                "answer_snippet": (resp.answer or "")[:120],
            }
        )
        logger.info(
            "trap %s refused=%s denied=%s cites=%d",
            qa.get("qid"),
            refused,
            resp.denied,
            len(resp.citations),
        )
    return records


def _load_traps(path: Path) -> list[dict]:
    traps: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("type") == "refusal-trap" or row.get("expected_denied"):
                traps.append(row)
    return traps


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="/chat 级拒答 eval harness（端到端真拒答正确率）")
    parser.add_argument(
        "--golden", type=Path, required=True, help="含 refusal-trap 行的 golden jsonl"
    )
    parser.add_argument("--out", type=Path, default=None, help="逐条审查结果写 jsonl（可选）")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    from authz.core import AclChecker
    from eval.run_eval import _admin_user
    from gen.client import LiteLLMGenerator
    from index.embedder import TEIEmbedder
    from index.es_store import ElasticFullTextStore
    from index.milvus_store import MilvusVectorStore
    from ingest.config import get_settings
    from ingest.db import get_sessionmaker
    from parse.storage import MinioParsedStorage
    from retrieval.core import RetrieveConfig
    from retrieval.rerank import TEIReranker

    traps = _load_traps(args.golden)
    if not traps:
        print(f"{args.golden} 无 refusal-trap 行")
        return 1

    settings = get_settings()
    session = get_sessionmaker()()
    generator = LiteLLMGenerator.from_settings(settings)  # chat-main=deepseek-v4-pro（生产生成模型）
    cfg = RetrieveConfig.from_settings(settings)
    # 审视 §5.31 🟡1：对齐生产 /chat（_retrieve_for_chat）与 run_eval——grep=auto。
    # refusal 陷阱多用虚构错误码/标准号（grep 敏感），grep 开关改变检索层拒答行为。
    cfg.use_grep = "auto"
    try:
        records = run_refusal_probe(
            traps,
            session=session,
            storage=MinioParsedStorage(settings),
            embedder=TEIEmbedder.from_settings(settings),
            vector_store=MilvusVectorStore.from_settings(settings),
            fulltext_store=ElasticFullTextStore.from_settings(settings),
            reranker=TEIReranker.from_settings(settings),
            checker=AclChecker(),
            cfg=cfg,
            generator=generator,
            user=_admin_user(),
        )
    finally:
        session.close()

    summary = summarize(records)
    print(f"\n拒答 harness 结果（n={summary['n']}）：{summary}")
    print("\n审查表（人工抽查：陷阱是否真'库里无答案' + 分类是否正确）：")
    print(f"{'qid':>10} {'refused':>7} {'denied':>6} {'reason':>22} | query | answer")
    for r in records:
        print(
            f"{r['qid']:>10} {str(r['refused']):>7} {str(r['denied']):>6} "
            f"{r['denied_reason']:>22} | {r['query'][:32]} | {r['answer_snippet'][:50]}"
        )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n逐条结果 → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
