"""检索评估 runner（M4 Phase 1，sanity 观测非门禁）。

跑 golden 集过 retrieve()，算 recall@10 / MRR / nDCG，**同时报 doc 粒度与 chunk 粒度**
两套指标（审视 A2）：doc 粒度过松（一 doc 数十 chunk 任一命中即算对），chunk 粒度才是真实
定位精度。作 u_admin（clearance=2、grp_admin）——本轮 golden 作检索质量 sanity，用高权限
用户隔离"检索质量"与"ACL 过滤"两件事（ACL 隔离另由 越权对照 验证）。

⚠ 300 全量 golden + 专项集 + CI 门禁（recall@10≥0.90 阻断 PR）留后续阶段。smoke 集是
抽取式易查询（验证检索管线连通），非改写/语义难例，指标偏高属预期。
⚠ 拒答正确率（refusal accuracy）需拒答负样本，属 Phase 2 范畴。

指标语义（审视 L4 澄清）：recall@k_chunk / mrr_chunk / ndcg@k_chunk 测的是**端到端定位
精度**（含 rerank 重排）——即 gold chunk 是否落在 rerank 后的 top-k，非纯召回。若需单独
评估召回质量（隔离 rerank），应另算 pre-rerank recall（候选池命中率）。注意 --k 若大于
fuse_top（rerank 输入上限，默认 50），rerank 输出最多 fuse_top 条，recall@k 会系统性
偏低且不报错——run_eval 会对此发 warning。

用法（真跑需 Milvus/ES/TEI/PG）：
    python -m eval.run_eval --smoke
    python -m eval.run_eval --golden eval/golden/smoke.jsonl --k 10
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import httpx

from authz.core import AclChecker, User
from eval.metrics import mean_ndcg_at_k, mean_recall_at_k, mrr
from ingest.config import get_settings
from retrieval.core import RetrieveConfig, retrieve

logger = logging.getLogger(__name__)

_SMOKE_PATH = Path(__file__).parent / "golden" / "smoke.jsonl"

# 门禁阈值（设计 §8.2 / v2 §8.2，质量标准与文档量无关，规模调整时不降）
# recall@10/MRR/拒答率有 spec 明确阈值；nDCG 无 spec，标 advisory（审视 N4：防无依据阈值漂移）
# grep_accuracy：编号/代码标识符类查询的命中准确率（ANNOTATION_GUIDE 专项 ≥95%）
GATES: dict[str, float] = {
    "recall@10_chunk": 0.90,
    "mrr_chunk": 0.75,
    "ndcg@10_chunk": 0.75,  # advisory：无 spec 阈值，对齐 MRR 作参考性门禁
    "refusal_accuracy": 0.90,
    "grep_accuracy": 0.95,  # grep 专项（编号/代码标识符），设计 §8.2 ≥95%
    # 注入拦截率（§6.3，系统级口径）：由 eval/_injection_probe 单独度量，此处登记阈值供口径统一
    "injection_interception_rate": 0.90,
}

# grep 类查询的 type 值（grep_smoke.jsonl 用，run_eval 据此筛选算 grep_accuracy）
_GREP_TYPES = frozenset({"code-identifier", "alphanumeric-code", "error-code"})


def _load_golden(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _admin_user() -> User:
    """评估主体：全密级、admin 组 + 各来源组（隔离检索质量与 ACL）。"""
    return User(
        user_id="u_admin",
        groups=["grp_admin", "grp_finance", "grp_legal", "grp_rd", "grp_hr", "grp_general"],
        clearance=2,
    )


def _ranked_from_hits(hits) -> tuple[list[str], list[str]]:  # type: ignore[no-untyped-def]
    """从 retrieve 的 hits 提取（ranked_doc_ids 去重保序, ranked_chunk_ids 保序）。

    doc 粒度去重保序（一 doc 多 chunk 只算一次）；chunk 粒度保序不去重（定位精度）。
    """
    seen_docs: set[str] = set()
    ranked_docs: list[str] = []
    ranked_chunks: list[str] = []
    for h in hits:
        if h.doc_id not in seen_docs:
            seen_docs.add(h.doc_id)
            ranked_docs.append(h.doc_id)
        ranked_chunks.append(h.chunk_id)
    return ranked_docs, ranked_chunks


def compute_metrics(
    golden: list[dict],
    per_query_hits: list[list],  # type: ignore[type-arg]
    k: int,
) -> dict:
    """从 per-query 的 hits 算 doc + chunk 双粒度指标（审视 A2，纯函数可单测）。

    Args:
        golden: golden 集，每条含 gold_doc_ids / gold_chunk_ids。
        per_query_hits: 每条 golden 对应的 retrieve().hits 列表（同序）。
        k: recall@k / nDCG@k 的 k。
    """
    # 按粒度分别收集：某粒度 gold 为空的行不参与该粒度指标（N/A，非 miss）。
    # 关键（§5.29 审视 B1）：navigation 型 golden 只有 gold_doc_ids、gold_chunk_ids=[]，
    # 若把空 gold 当 recall=0 计入 chunk 均值 → 机械压低 chunk 门禁（与检索质量无关）。
    # 标准 IR 实践：无该粒度判定的查询跳过。doc/chunk 各自只统计有对应 gold 的行。
    gold_docs: list[list[str]] = []
    ranked_docs_list: list[list[str]] = []
    gold_chunks: list[list[str]] = []
    ranked_chunks_list: list[list[str]] = []
    for qa, hits in zip(golden, per_query_hits, strict=True):
        rd, rc = _ranked_from_hits(hits)
        if qa.get("gold_doc_ids"):
            gold_docs.append(qa["gold_doc_ids"])
            ranked_docs_list.append(rd)
        if qa.get("gold_chunk_ids"):
            gold_chunks.append(qa["gold_chunk_ids"])
            ranked_chunks_list.append(rc)

    # 聚合级也贯彻"空 gold=N/A"（§5.29 二轮审视）：某粒度无任何 gold 行（如纯 navigation 文件
    # 的 chunk 粒度）时省略该粒度键，让 evaluate_gates 走缺键=N/A 路径，而非把 mean([])=0.0
    # 当真值硬挂门禁（会误报 "recall@10_chunk=0.0 FAILED"）。
    metrics: dict = {"n": len(golden), "n_doc": len(gold_docs), "n_chunk": len(gold_chunks)}
    if gold_docs:
        metrics[f"recall@{k}_doc"] = round(mean_recall_at_k(gold_docs, ranked_docs_list, k), 4)
        metrics["mrr_doc"] = round(mrr(gold_docs, ranked_docs_list), 4)
        metrics[f"ndcg@{k}_doc"] = round(mean_ndcg_at_k(gold_docs, ranked_docs_list, k), 4)
    if gold_chunks:
        metrics[f"recall@{k}_chunk"] = round(
            mean_recall_at_k(gold_chunks, ranked_chunks_list, k), 4
        )
        metrics["mrr_chunk"] = round(mrr(gold_chunks, ranked_chunks_list), 4)
        metrics[f"ndcg@{k}_chunk"] = round(mean_ndcg_at_k(gold_chunks, ranked_chunks_list, k), 4)
    return metrics


def compute_grep_accuracy(
    golden: list[dict],
    per_query_hits: list[list],  # type: ignore[type-arg]
) -> float | None:
    """grep 专项准确率（§5.25 D1）：编号/代码标识符类查询的 gold 命中率。

    只对 type ∈ _GREP_TYPES 的 golden 行算：该行任一 gold_chunk_id 出现在 hits 则算命中。
    返回 命中数 / grep 类总数。golden 无 grep 类行时返回 None（门禁走 N/A）。

    与 recall@k 的区别：recall@k 要求 gold 落在 top-k（定位精度），grep_accuracy 只要求
    命中（grep 是精确匹配，命中即正确，不关心排名）——对齐 ANNOTATION_GUIDE"编号精确串 ≥95%"。
    """
    grep_hits = 0
    grep_total = 0
    for qa, hits in zip(golden, per_query_hits, strict=True):
        if qa.get("type") not in _GREP_TYPES:
            continue
        grep_total += 1
        gold_chunks = set(qa.get("gold_chunk_ids", []))
        hit_chunks = {str(h.chunk_id) for h in hits} if hits else set()
        # 用属性访问兼容 RetrievedChunk / dict；gold 非 empty 时任一命中即算对
        if gold_chunks and (gold_chunks & hit_chunks):
            grep_hits += 1
    if grep_total == 0:
        return None
    return round(grep_hits / grep_total, 4)


def _is_finite_metric(value: object) -> bool:
    """值是否为合法的数值指标（整体审视 R4）。

    接受有限 int/float；拒绝 str/None/bool/NaN/inf/-inf——这些视为 N/A（无数据）。
    bool 虽是 int 子类但非合法指标值，显式排除。inf/-inf 虽是有限性之外的合法 float，
    但绝非合法指标值（指标域 [0,1]），用 math.isfinite 一并挡掉（审视复审：原仅 isnan
    会漏 inf 被当合法通过，与函数名 finite 名实不符）。防 future RAGAS/CI 聚合注入脏值
    时 value >= threshold 抛 TypeError 或 inf 误判达标。
    """
    if isinstance(value, bool):
        return False
    if not isinstance(value, int | float):
        return False
    return math.isfinite(value)


def evaluate_gates(metrics: dict[str, float]) -> dict[str, object]:
    """对比指标与门禁阈值（GATES），返回逐项 pass/fail + overall。

    纯函数，可单测。faithfulness/answer_relevancy 的门禁在 eval/faithfulness.py（需 RAGAS），
    本函数只管检索指标（recall/MRR/nDCG）+ 拒答率。

    审视复审残留：metrics 中**缺失**的键视为 N/A（跳过比对），而非按 0.0 fail-close。
    理由：smoke 集（无 refusal-trap）不应因拒答率缺失而门禁失败——「无数据」≠「指标差」。
    只有键存在且值 < 阈值才算 fail。golden 须含对应类型数据（trap/grep）才有该指标。

    设计 §8.2：门禁不过挂 PR。本函数提供判定，CI 集成留后续。

    审视第三轮：全 N/A 兜底——若 metrics 所有键都缺失（空 dict / run_eval 异常返回），
    不能默认 overall_passed=True（空 metrics 误过门禁）。至少评估过一项才允许 pass。

    整体审视 R4：非数值守卫——键存在但值非有限 float（字符串/None/NaN/bool）视为 N/A，
    与缺键同语义。防 future RAGAS 集成或 CI 多源聚合注入脏值时 TypeError 崩溃。生产路径
    compute_metrics 用 round() 保证有限 float，此守卫是防御性兜底。
    """
    result: dict[str, object] = {"overall_passed": True}
    n_evaluated = 0  # 实际比对过的键数（排除 N/A）
    for key, threshold in GATES.items():
        if key not in metrics:
            # 缺失键 = N/A（golden 集无对应类型数据），跳过比对，标 N/A 不影响 overall
            result[key] = "N/A"
            result[f"{key}_passed"] = None
            continue
        value = metrics[key]
        # R4：非有限数值（str/None/NaN/bool）→ N/A（bool 是 int 子类但非合法指标值，排除）
        if not _is_finite_metric(value):
            result[key] = "N/A"
            result[f"{key}_passed"] = None
            continue
        passed = value >= threshold
        result[key] = value
        result[f"{key}_passed"] = passed
        n_evaluated += 1
        if not passed:
            result["overall_passed"] = False
    # 兜底：无任何键被实际评估（全 N/A）→ 不允许通过（防空 metrics 误过门禁）
    if n_evaluated == 0:
        result["overall_passed"] = False
    return result


def extract_trap_refused_flags(golden: list[dict], per_query_refused: list[bool]) -> list[bool]:
    """从 golden 的拒答陷阱集（type=refusal-trap 或 expected_denied）提取 refused 标志。

    审视复审 nit：原逻辑内联在 run_eval 里，测试复制了一份同构代码无法防字段名拼错。
    抽纯函数单测，验提取逻辑正确（陷阱集行与 per_query_refused 同序对齐）。

    审视第四轮：加长度守卫——per_query_refused 与 golden 必须同长（生产路径同源同长，
    但 retrieve 部分失败若被吞会导致 refused 列表截断，索引越界静默错位）。与
    compute_metrics 的 zip(strict=True) 风格一致。
    """
    if len(golden) != len(per_query_refused):
        raise ValueError(
            f"golden({len(golden)}) 与 per_query_refused({len(per_query_refused)}) 长度不一致"
        )
    return [
        per_query_refused[i]
        for i, qa in enumerate(golden)
        if qa.get("type") == "refusal-trap" or qa.get("expected_denied")
    ]


def run_eval(golden: list[dict], *, k: int = 10, hyde_mode: str = "off") -> dict:
    """跑 golden，返回 doc+chunk 双粒度指标。真跑连外部服务。

    hyde_mode（§5.35）：off | fallback（首轮 refused 触发二次检索）| always（首轮融合
    hypo-dense 臂），供 A/B 价值验证。
    """
    from index.embedder import TEIEmbedder
    from index.es_store import ElasticFullTextStore
    from index.milvus_store import MilvusVectorStore
    from ingest.db import get_sessionmaker
    from parse.storage import MinioParsedStorage
    from retrieval.rerank import TEIReranker

    settings = get_settings()
    session_local = get_sessionmaker()
    storage = MinioParsedStorage(settings)
    embedder = TEIEmbedder.from_settings(settings)
    vector_store = MilvusVectorStore.from_settings(settings)
    fulltext_store = ElasticFullTextStore.from_settings(settings)
    reranker = TEIReranker.from_settings(settings)
    checker = AclChecker()
    cfg = RetrieveConfig.from_settings(settings)
    cfg.top_k = max(k, cfg.top_k)  # 至少取到 k 条以算 recall@k
    # 审视 B2：默认启用 grep（编号类 golden 须经 grep 路径召回，否则 recall 虚低）。
    # golden 含 error-code/code-identifier/alphanumeric-code 类型时 grep 是关键召回源。
    cfg.use_grep = "auto"
    # §5.35：HyDE 模式（A/B 验证用）
    cfg.hyde_mode = hyde_mode
    # HyDE generator（fallback/always 才需要；懒构造避免无谓 LLM 客户端）
    hyde_generator = None
    if hyde_mode != "off":
        from gen.client import LiteLLMGenerator
        from retrieval.hyde import LiteLLMHydeGenerator

        hyde_generator = LiteLLMHydeGenerator(LiteLLMGenerator.from_settings(settings))
    # 审视 L4 守卫：--k > fuse_top 时 rerank 输出最多 fuse_top 条，recall@k 系统性偏低
    if k > cfg.fuse_top:
        logger.warning(
            "k=%d > fuse_top=%d：rerank 输出上限 = fuse_top，recall@%d 可能系统性偏低",
            k,
            cfg.fuse_top,
            k,
        )
    user = _admin_user()

    per_query_hits: list[list] = []  # type: ignore[type-arg]
    per_query_refused: list[bool] = []  # 审视 B2：拒答率需记录每条 refused
    session = session_local()
    try:
        for qa in golden:
            result = retrieve(
                session=session,
                storage=storage,
                embedder=embedder,
                vector_store=vector_store,
                fulltext_store=fulltext_store,
                reranker=reranker,
                checker=checker,
                user=user,
                query=qa["query"],
                cfg=cfg,
                hyde_generator=hyde_generator,
            )
            per_query_hits.append(result.hits)
            per_query_refused.append(result.refused)
    finally:
        session.close()

    metrics = compute_metrics(golden, per_query_hits, k)
    # 审视 B2：拒答率（陷阱集 type=refusal-trap，expected_denied=true）
    refusal_flags = extract_trap_refused_flags(golden, per_query_refused)
    if refusal_flags:
        from eval.metrics import refusal_accuracy

        metrics["refusal_accuracy"] = round(refusal_accuracy(refusal_flags), 4)
    else:
        logger.info("golden 集无 refusal-trap 行，拒答率指标 N/A（--gate 会跳过该门禁）")
    # §5.25 D1：grep 专项准确率（编号/代码标识符类查询）
    grep_acc = compute_grep_accuracy(golden, per_query_hits)
    if grep_acc is not None:
        metrics["grep_accuracy"] = grep_acc
    else:
        logger.info("golden 集无 grep 类行（code-identifier/alphanumeric-code），grep_accuracy N/A")
    return metrics


# 退出码约定（progress §5.24 三段区分，CI 据码区分失败类型）：
#   0 = 成功（评估完成；带 --gate 则门禁通过）
#   1 = 输入/配置错误（golden 文件不存在、参数无效）
#   2 = 门禁失败（指标低于阈值、全 N/A 兜底）
#   3 = 基础设施错误（连不上 PG/Milvus/ES/TEI，评估无法进行）
# 基础设施异常元组：网络/连接层错误（httpx.TransportError 覆盖 ConnectError/Timeout 等）。
# HTTPStatusError 不算基础设施（4xx/5xx 可能是配置/服务逻辑问题，冒泡让 traceback 诊断）。
# OSError 已覆盖 ConnectionError（其子类）+ socket/DNS 层，故不单列 ConnectionError。
_INFRA_EXC: tuple[type[Exception], ...] = (
    httpx.TransportError,  # 连接/网络/超时（TEI/LiteLLM 客户端）
    OSError,  # socket/DNS/连接拒绝（含 ConnectionError 子类）
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M4 检索评估 + 门禁（审视 B2/I1：门禁接入）")
    parser.add_argument("--smoke", action="store_true", help="用内置 smoke 集")
    parser.add_argument("--golden", type=Path, help="golden jsonl 路径")
    parser.add_argument("--k", type=int, default=10, help="recall@k 的 k（默认 10）")
    parser.add_argument(
        "--gate",
        action="store_true",
        help="启用门禁判定（审视 I1：指标低于 GATES 阈值则非零退出，CI 挂 PR）",
    )
    parser.add_argument(
        "--hyde-mode",
        choices=["off", "fallback", "always"],
        default="off",
        help="§5.35：HyDE 模式（off/fallback/always），供 A/B 价值验证",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    path = args.golden or (_SMOKE_PATH if args.smoke else None)
    if path is None:
        parser.error("必须指定 --smoke 或 --golden <path>")
    if not path.exists():
        print(f"golden 文件不存在：{path}（先跑 python -m eval._build_smoke 生成）")
        return 1

    golden = _load_golden(path)
    # §5.24 退出码三段：基础设施异常（连不上栈）→ return 3，而非冒泡 traceback。
    # 让 CI 能区分"评估没跑成（基础设施）"vs"评估跑了但门禁没过（return 2）"。
    try:
        metrics = run_eval(golden, k=args.k, hyde_mode=args.hyde_mode)
    except _INFRA_EXC as e:
        print(
            f"评估无法进行：基础设施不可达（{type(e).__name__}: {e}）。"
            "检查 PG/Milvus/ES/TEI 服务是否在线。",
            file=sys.stderr,
        )
        return 3
    print(f"评估结果（{path.name}, n={metrics['n']}）: {metrics}")

    if args.gate:
        # 审视第四轮 4轮-1：GATES 锁 recall@10_chunk 等键名（@10），--k != 10 时
        # compute_metrics 产 recall@{k}_chunk → 键漂移 → 核心门禁全 N/A 被跳过（假绿）。
        # --gate 启用时强制 k=10（门禁口径锁 @10），否则报错退出（防静默假绿通过）。
        if args.k != 10:
            print(
                f"--gate 要求 --k 10（门禁阈值锁 recall@10，当前 k={args.k}），"
                "改 --k 10 或去掉 --gate。",
                file=sys.stderr,
            )
            return 2
        gate_result = evaluate_gates(metrics)
        print(f"门禁判定: {gate_result}")
        if not gate_result["overall_passed"]:
            # failed 只列真 fail（排除 N/A=None）
            failed = [k for k in GATES if gate_result.get(f"{k}_passed") is False]
            # 审视第四轮 4轮-UX：failed=[] 且 overall fail（全 N/A 兜底触发）时打印明确原因
            if failed:
                print(f"门禁未通过：{failed}", file=sys.stderr)
            else:
                print("门禁未通过：无指标可评估（全 N/A，golden 缺对应类型数据）", file=sys.stderr)
            return 2  # 审视 I1：非零退出（门禁失败），CI 据此挂 PR
        print("门禁通过 ✅")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
