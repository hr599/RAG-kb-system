"""Golden set 候选 QA 自动生成（设计 §8.1 SOP 第 1 步）。

用 RAGAS TestsetGenerator 从语料分层抽样生成 600 候选 QA + 标注来源 chunk，
输出 candidates.jsonl 供 2 人交叉审核收敛到 300（见 ANNOTATION_GUIDE.md）。

依赖策略：ragas 在 pyproject [eval] 可选组，未装时 graceful 退出 + 提示安装。
真跑需连 PG（读 manifest）+ MinIO（读 content.md）+ LiteLLM（TestsetGenerator 调 LLM）。

架构（Phase 2g）：分层抽样 + 文档读取 + 输出是纯函数（可离线 TDD）；RAGAS TestsetGenerator
调用做成可注入 qa_generator 回调（默认走 RAGAS，测试用 mock）。这样纯逻辑可测、
RAGAS 真跑逻辑可隔离。

用法（真跑需装 eval 依赖 + 连外部服务）：
    pip install -e ".[eval]"
    python -m eval._build_golden --limit 600 --out eval/golden/candidates.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

logger = logging.getLogger(__name__)

_OUT_DEFAULT = Path(__file__).parent / "golden" / "candidates.jsonl"

# 分层抽样配比（设计 §8.1）：按来源/模态
_SOURCE_RATIO = {
    "cninfo": 0.40,  # 财报为主，中文长文
    "arxiv": 0.25,  # 学术，公式/英文
    "github": 0.25,  # 代码，grep 敏感
    "office_synth": 0.10,  # 合成 Office，多模态
}

# qa_generator 类型：接收 [(doc_id, content)] 列表 → 候选 QA dict 列表
# （对齐 ANNOTATION_GUIDE schema：qid/query/gold_doc_ids/gold_chunk_ids/source/type）
QaGenerator = Callable[[list[tuple[str, str]]], list[dict]]


def sample_stratified(
    manifest: dict[str, list[str]], *, total: int, seed: int = 42
) -> dict[str, int]:
    """按 _SOURCE_RATIO 分层抽样，返回各源分配的文档数（配额）。

    Args:
        manifest: {source: [doc_id, ...]} 各源可用文档列表
        total: 目标候选总数（600 起步）
        seed: 随机种子（当前仅占位——配额计算是确定性纯函数无随机性；
            留供未来扩展"从配额内随机选具体 doc_id"时复现用）

    Returns:
        {source: n} 各源分配的文档数。某源可用不足配额时截断到可用数。
        截断后剩余配额不重新分配（保守——避免某源过度代表）。

    注意：配额用 round(total * ratio) 独立舍入，求和可能与 total 差 ±2
    （如 total=55 → 22+14+14+6=56）。对 600 候选池→人工收敛 300 的流程影响可忽略。
    """
    rng = random.Random(seed)
    allocation: dict[str, int] = {}
    for src, ratio in _SOURCE_RATIO.items():
        quota = round(total * ratio)
        available = len(manifest.get(src, []))
        # 截断到可用数（不越界）；至少 0
        allocation[src] = max(0, min(quota, available))
    _ = rng  # seed 当前未生效（配额计算确定性）；留供未来随机选 doc 时复现
    return allocation


def write_candidates(candidates: list[dict], out: Path) -> int:
    """写候选 QA 到 jsonl（每行一条，schema 对齐 ANNOTATION_GUIDE）。

    Returns: 写入条数。
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for c in candidates:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return len(candidates)


def _default_qa_generator(docs: list[tuple[str, str]]) -> list[dict]:
    """默认 qa_generator：走 RAGAS TestsetGenerator（需 ragas 装好 + 连 LiteLLM）。

    ragas 未装时抛 RuntimeError（build_candidates 上层 graceful 提示安装）。
    """
    try:
        from ragas.testset.generator import TestsetGenerator  # noqa: F401
    except ImportError as e:
        raise RuntimeError("ragas 未安装，无法生成候选 QA") from e
    # RAGAS TestsetGenerator 真实调用逻辑（设计 §8.1）：
    #   1. docs → Dataset（RAGAS 格式）
    #   2. generator.generate_with_langchain_docs / adapt 等
    #   3. 返回 Testset → 转 candidates schema
    # 真跑逻辑待 ragas 装好后接入（依赖 RAGAS API 版本，留 ANNOTATION_GUIDE 流程）
    raise NotImplementedError(
        "RAGAS TestsetGenerator 真跑逻辑待接入（需 ragas 装好 + 连 LiteLLM，见 ANNOTATION_GUIDE.md）"
    )


def build_candidates(
    *,
    total: int = 600,
    out: Path = _OUT_DEFAULT,
    qa_generator: QaGenerator | None = None,
    manifest: dict[str, list[str]] | None = None,
    content_reader: Callable[[str], str] | None = None,
) -> int:
    """分层抽样 + 读文档 + qa_generator 生成候选 QA + 写 jsonl。

    Args:
        total: 目标候选总数
        out: 输出 jsonl 路径
        qa_generator: 候选 QA 生成回调（默认走 RAGAS；测试可注入 mock）
        manifest: {source: [doc_id]} 各源可用文档（默认 None→真跑时从 PG 读，测试注入）
        content_reader: doc_id→content.md 文本回调（默认 None→真跑时从 MinIO 读，测试注入）

    Returns:
        生成的候选条数；qa_generator 抛 RuntimeError（ragas 未装）返回 -1。
    """
    qa_generator = qa_generator or _default_qa_generator

    # manifest / content_reader 真跑默认从 PG/MinIO 读（留接入点）；测试注入 mock
    if manifest is None:
        manifest = _load_manifest_from_pg()
    if content_reader is None:
        content_reader = _load_content_from_minio()

    # 分层抽样
    allocation = sample_stratified(manifest, total=total)
    logger.info("分层抽样配额：%s", allocation)

    # 按配额选 doc + 读 content
    rng = random.Random(42)
    selected_docs: list[tuple[str, str]] = []  # (doc_id, content)
    for src, n in allocation.items():
        docs = manifest.get(src, [])
        chosen = rng.sample(docs, min(n, len(docs)))
        for doc_id in chosen:
            try:
                content = content_reader(doc_id)
                selected_docs.append((doc_id, content))
            except Exception:  # noqa: BLE001 — 单文档读取失败不中断整体
                logger.warning("读取 doc %s content 失败，跳过", doc_id, exc_info=True)

    # 生成候选 QA
    try:
        candidates = qa_generator(selected_docs)
    except RuntimeError as e:
        logger.error("%s。安装后重试：pip install -e '.[eval]'\n标注规则见 ANNOTATION_GUIDE.md", e)
        return -1

    return write_candidates(candidates, out)


def _load_manifest_from_pg() -> dict[str, list[str]]:
    """真跑：从 PG 读 manifest（{source: [doc_id]}）。

    按 source 分组读 is_current 的 doc_id（只取当前版本，对齐索引/对账口径）。
    真跑连 PG（get_sessionmaker）；离线测试注入 manifest dict 绕过此函数。
    """
    from sqlalchemy import select

    from ingest.db import get_sessionmaker
    from ingest.models import Document

    session_local = get_sessionmaker()
    session = session_local()
    try:
        rows = session.execute(
            select(Document.source, Document.doc_id).where(Document.is_current == True)  # noqa: E712
        ).all()
    finally:
        session.close()
    manifest: dict[str, list[str]] = {}
    for source, doc_id in rows:
        manifest.setdefault(source or "unknown", []).append(str(doc_id))
    logger.info("PG manifest 读取：%s", {k: len(v) for k, v in manifest.items()})
    return manifest


def _load_content_from_minio() -> Callable[[str], str]:
    """真跑：返回 doc_id→content.md 读取函数（从 MinIO kb-parsed bucket 读）。

    复用 parse.storage.MinioParsedStorage.read_content_md（同款 MinIO 客户端）。
    真跑连 MinIO；离线测试注入 content_reader 回调绕过此函数。
    """
    from ingest.config import get_settings
    from parse.storage import MinioParsedStorage

    settings = get_settings()
    storage = MinioParsedStorage(settings)

    def _read(doc_id: str) -> str:
        from uuid import UUID

        content = storage.read_content_md(UUID(doc_id))
        # 自审 I4：空 content 可能是 MinIO 连接挂掉（返回空串）或对象不存在。
        # 不静默返回空——warn 让 build_candidates 的 except 能感知"大面积读取失败"。
        if not content or not content.strip():
            logger.warning("doc %s 的 content 为空（可能 MinIO 未连接或对象缺失）", doc_id)
        return content

    return _read


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Golden set 候选 QA 自动生成（RAGAS）")
    parser.add_argument("--limit", type=int, default=600, help="候选总数（默认 600）")
    parser.add_argument("--out", type=Path, default=_OUT_DEFAULT, help="输出 jsonl 路径")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    n = build_candidates(total=args.limit, out=args.out)
    if n < 0:
        print("ragas 未安装或生成失败，无法生成候选。请先：pip install -e '.[eval]'")
        return 1
    print(f"生成 {n} 候选 → {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
