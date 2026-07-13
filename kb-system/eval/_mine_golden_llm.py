"""Tier 2 LLM 步：semantic（语义改写）+ refusal-trap（拒答陷阱）golden（progress §5.30）。

在 `_mine_golden.py` 确定性核心之上，用 GLM（经 LiteLLM，默认 chat-cheap 更快）生成两类需 LLM 的 golden：

- **semantic（60）**：把 information 型 golden 的 query（一句来自 chunk 的真实陈述）**改写**成用词不同、
  语义等价的问题（测语义召回——BM25 应 miss、dense 应 catch）。**gold 继承自源 information 行**
  （doc_id/chunk_id 不变）→ **非循环**（gold 来自源抽取出处，非检索结果）。带词汇重合护栏：改写与
  原句重合过高（没真改）则重试/跳过。
- **refusal-trap（30）**：GLM 造"看似合理、库里实际无答案"的查询。gold 空、expected_denied=true。
  **无法完全自动验真**（"库里无答案"是语义判断）→ 产出后**需人工抽查真伪**（标记提示）。不按"检索是否
  拒答"过滤（那会使拒答率恒 100%，同 §5.29 非循环原则）。

LLM 输出不可复现（同 seed 源行选择确定，但改写文本随模型波动）。产出写独立文件
`eval/golden/main_llm.jsonl`（与确定性 main.jsonl 分开），合并后一起喂 run_eval。
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
from collections.abc import Sequence
from pathlib import Path

from gen.prompt import Message

logger = logging.getLogger(__name__)

_MAIN_DEFAULT = Path(__file__).parent / "golden" / "main.jsonl"
_OUT_DEFAULT = Path(__file__).parent / "golden" / "main_llm.jsonl"

_MIN_QUERY_LEN = 6
_MAX_QUERY_LEN = 80
# 改写与原句的字符 bigram Jaccard 上限：超过说明没真换词（语义型要求低词汇重合）
_OVERLAP_MAX = 0.5

_PARAPHRASE_SYSTEM = (
    "你是查询改写助手。用户给你一句来自文档的陈述。请把它改写成一个用户可能用来检索到这句话所在"
    "文档的【问题】。要求：语义等价、尽量换用同义词和不同表述、不要照抄原句的词语、只输出问题本身，"
    "不要任何解释、编号或引号。"
)

_REFUSAL_SYSTEM = (
    "你在为一个企业知识库的检索系统构造【拒答测试集】。该知识库只包含四类内容："
    "①中国上市公司年报 ②arXiv 学术论文 ③VS Code 相关代码/文档 ④合成的公司管理制度。"
    "请生成一批【看起来合理、像是该知识库能回答、但库里绝对查不到答案】的查询。"
    "要点：必须是具体到无法泛泛命中的问题——用**虚构的**公司名/错误码/标准号/产品型号/论文标题，"
    "或明确超出上述四类领域（医疗诊断、法律咨询、实时天气、体育赛事等）。"
    "不要用'分析某年市场走势''某领域现状趋势'这类宽泛问题（库里年报可能部分沾边，不算干净陷阱）。"
    "本批请侧重：{focus}。每行一个查询，用 `1. ` 数字编号，共 {n} 个，不要输出任何解释。"
)

# 按批轮换的领域侧重，增加多样性、降低跨批重复被去重的损耗
_REFUSAL_FOCUS = [
    "虚构上市公司的具体财务数字（如某虚构公司某年某季度的净利润/营收）",
    "不存在的错误码、软件版本或 VS Code 功能（用明显虚构的编号）",
    "虚构的国家标准号/行业标准号/专利号",
    "完全超出四类领域的问题（医疗、法律、天气、体育、烹饪等）",
    "虚构的 arXiv 论文标题或不存在的学术成果",
    "虚构公司管理制度里不存在的具体条款/流程编号",
]


def _char_bigrams(s: str) -> set[str]:
    """字符 bigram 集合（去空白）。用于估计两句的词汇/字面重合。"""
    t = re.sub(r"\s+", "", s)
    return {t[i : i + 2] for i in range(len(t) - 1)} if len(t) >= 2 else {t}


def lexical_overlap(a: str, b: str) -> float:
    """两句的字符 bigram Jaccard 重合度 [0,1]。0=完全不同用词，1=字面几乎相同。"""
    ba, bb = _char_bigrams(a), _char_bigrams(b)
    if not ba or not bb:
        return 0.0
    inter = len(ba & bb)
    union = len(ba | bb)
    return inter / union if union else 0.0


def is_low_overlap(original: str, paraphrase: str, threshold: float = _OVERLAP_MAX) -> bool:
    """改写是否合格：非空、长度合规、与原句字面重合低于阈值（确保真是"语义型"低重合查询）。"""
    p = paraphrase.strip()
    if not (_MIN_QUERY_LEN <= len(p) <= _MAX_QUERY_LEN):
        return False
    return lexical_overlap(original, p) < threshold


def parse_numbered_list(text: str) -> list[str]:
    """解析 GLM 的编号列表输出（`1. xxx` / `1、xxx` / `- xxx`）为查询列表，去编号/项目符号。"""
    items: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        # 去 "1. " / "1、" / "1) " / "- " / "* " 前缀
        line = re.sub(r"^\s*(\d+\s*[.、)]\s*|[-*]\s+)", "", line).strip()
        # 去包裹引号
        line = line.strip("\"'“”‘’").strip()
        if line:
            items.append(line)
    return items


def build_paraphrase_messages(sentence: str) -> list[Message]:
    return [
        Message(role="system", content=_PARAPHRASE_SYSTEM),
        Message(role="user", content=sentence),
    ]


def build_refusal_messages(n: int, focus: str = "不限") -> list[Message]:
    return [
        Message(role="system", content=_REFUSAL_SYSTEM.format(n=n, focus=focus)),
        Message(role="user", content=f"请生成 {n} 个拒答测试查询，侧重：{focus}。"),
    ]


def _make_semantic_row(qid: str, query: str, source_row: dict) -> dict:
    """semantic 行：query=改写，gold 继承自源 information 行（非循环）。"""
    return {
        "qid": qid,
        "query": query,
        "gold_doc_ids": source_row.get("gold_doc_ids", []),
        "gold_chunk_ids": source_row.get("gold_chunk_ids", []),
        "source": source_row.get("source"),
        "type": "semantic",
        "origin_qid": source_row.get("qid"),  # 溯源：改写自哪条 information
    }


def _make_refusal_row(qid: str, query: str) -> dict:
    """refusal-trap 行：gold 空、expected_denied=true。needs_review 提示人工验真。"""
    return {
        "qid": qid,
        "query": query,
        "gold_doc_ids": [],
        "gold_chunk_ids": [],
        "source": None,
        "type": "refusal-trap",
        "expected_denied": True,
        "needs_review": True,  # 库里"无答案"无法自动验真，需人工抽查
    }


def generate_semantic_rows(  # type: ignore[no-untyped-def]
    gen,
    source_rows: list[dict],
    *,
    n: int,
    seed: int = 42,
    max_attempts: int = 2,
) -> list[dict]:
    """从 information 源行改写出 n 条 semantic golden（带词汇重合护栏）。

    对每个源行调 gen 改写；重合过高则重试至多 max_attempts 次，仍不合格则跳过换下一个源行。
    """
    rng = random.Random(seed)
    pool = [r for r in source_rows if r.get("type") == "information" and r.get("query")]
    rng.shuffle(pool)
    rows: list[dict] = []
    idx = 1
    for src in pool:
        if len(rows) >= n:
            break
        original = src["query"]
        for _attempt in range(max_attempts):
            try:
                para = gen.generate(build_paraphrase_messages(original)).strip()
            except Exception:  # noqa: BLE001 — 单条改写失败不中断整体，跳过
                logger.warning("改写失败 qid=%s，跳过", src.get("qid"), exc_info=True)
                break
            if is_low_overlap(original, para):
                rows.append(_make_semantic_row(f"sem-{idx:04d}", para, src))
                idx += 1
                break
        else:
            logger.info("qid=%s 改写重合过高（%d 次未达标），跳过", src.get("qid"), max_attempts)
    logger.info("semantic 生成 %d/%d 条", len(rows), n)
    return rows


def generate_refusal_rows(gen, *, n: int, batch: int = 15) -> list[dict]:  # type: ignore[no-untyped-def]
    """GLM 批量造 n 条拒答陷阱（分批请求，去重）。产出需人工抽查真伪（needs_review）。"""
    seen: set[str] = set()
    rows: list[dict] = []
    idx = 1
    attempts = 0
    max_attempts = 12  # GLM-4-Flash 跨批易重复被去重，放宽上限以补齐配额
    while len(rows) < n and attempts < max_attempts:
        focus = _REFUSAL_FOCUS[attempts % len(_REFUSAL_FOCUS)]  # 轮换领域侧重，增多样性
        attempts += 1
        want = min(batch, (n - len(rows)) * 2)  # 多要些防去重/解析损耗
        try:
            text = gen.generate(build_refusal_messages(want, focus=focus))
        except Exception:  # noqa: BLE001 — 批失败重试
            logger.warning("拒答陷阱生成批失败（第 %d 次）", attempts, exc_info=True)
            continue
        for q in parse_numbered_list(text):
            if len(rows) >= n:
                break
            if not (_MIN_QUERY_LEN <= len(q) <= _MAX_QUERY_LEN) or q in seen:
                continue
            seen.add(q)
            rows.append(_make_refusal_row(f"ref-{idx:04d}", q))
            idx += 1
    logger.info("refusal-trap 生成 %d/%d 条（%d 批）", len(rows), n, attempts)
    return rows


def write_jsonl(rows: list[dict], out: Path) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tier 2 LLM 步：semantic + refusal-trap golden")
    parser.add_argument(
        "--main", type=Path, default=_MAIN_DEFAULT, help="确定性 main.jsonl（semantic 源）"
    )
    parser.add_argument("--out", type=Path, default=_OUT_DEFAULT)
    parser.add_argument("--n-semantic", type=int, default=60)
    parser.add_argument("--n-refusal", type=int, default=30)
    parser.add_argument(
        "--model", default="chat-cheap", help="LiteLLM 模型别名（默认 chat-cheap 更快）"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    from gen.client import LiteLLMGenerator
    from ingest.config import get_settings

    settings = get_settings()
    gen = LiteLLMGenerator(
        settings.litellm_base_url,
        settings.litellm_master_key,
        model=args.model,
    )

    source_rows = _load_jsonl(args.main)
    semantic = generate_semantic_rows(gen, source_rows, n=args.n_semantic, seed=args.seed)
    refusal = generate_refusal_rows(gen, n=args.n_refusal)
    rows = semantic + refusal

    n = write_jsonl(rows, args.out)
    print(f"写入 {n} 行（semantic {len(semantic)} + refusal {len(refusal)}）→ {args.out}")
    print("提示：refusal-trap 行 needs_review=true，请人工抽查'库里确实无答案'。")
    print(f"合并度量：run_eval --golden {args.main} 与 {args.out}（或 cat 合并）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
