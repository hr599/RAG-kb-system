"""chunk 质量探针 —— 用数据量化"切得好不好"（内在结构代理指标）。

**重要**：这些是**内在代理指标**（测"没切碎/没丢内容/切口整齐"），不是最终判据。
chunk 的终审是 M4 golden set 上的 recall@10 / MRR（切分绑检索指标调）。本探针只回答
"结构上是否健康、要不要在索引前硬化切分"。

指标（整体 + 按来源）：
    - 检索单元大小分布（child/叶子/表/码，排除仅回填的 parent）：中位/p90/直方图
    - 碎块率：检索单元 text 块 < 50 token 占比（低价值噪声，越低越好）
    - 超大率：检索单元 > 1024 token（2×目标）占比
    - 切口质量：text 检索单元以句末标点/换行收尾的占比（近似"没切在句中"）
    - 覆盖率下限：每文档 检索单元字符数 / content.md 字符数（含 overlap 通常 ≥1；<0.9 疑似丢内容）
    - 类型分布 + parent/检索单元计数

用法（连本机 PG+MinIO 映射端口）：
    export DATABASE_URL="postgresql+psycopg://kb:change-me@localhost:5432/kb"
    export MINIO_ENDPOINT="localhost:9000"
    python -m chunk._quality              # 全量
    python -m chunk._quality --source cninfo
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field

TINY_TOKENS = 50  # < 此值算碎块（噪声）
HUGE_TOKENS = 1024  # > 此值算超大块（2×目标 512）
COVERAGE_FLOOR = 0.9  # 覆盖率 < 此值疑似丢内容
_SENTENCE_ENDERS = "。！？.!?…；;：:\n）)》”\"'`"


@dataclass
class QualityAgg:
    """质量聚合（整体或单来源）。"""

    docs: int = 0
    chunks: int = 0
    parents: int = 0  # 仅回填（被别的 chunk 指为 parent）
    units: int = 0  # 检索单元（child/叶子/表/码）
    type_counts: dict[str, int] = field(default_factory=dict)
    unit_tokens: list[int] = field(default_factory=list)  # 检索单元 token（算分布）
    tiny_units: int = 0  # text 检索单元 < TINY_TOKENS
    huge_units: int = 0  # 检索单元 > HUGE_TOKENS
    text_units: int = 0  # text 类检索单元（切口质量分母）
    clean_cut_units: int = 0  # 以句末收尾的 text 检索单元
    coverage_ratios: list[float] = field(default_factory=list)
    low_coverage_docs: int = 0  # 覆盖率 < COVERAGE_FLOOR


def _parent_seqs(records: list[dict]) -> set[int]:
    """被任一 chunk 的 parent_seq 指向的 seq 集合 = 仅回填的 parent。"""
    return {r["parent_seq"] for r in records if r.get("parent_seq") is not None}


def accumulate(agg: QualityAgg, records: list[dict], content_len: int) -> None:
    """把一篇文档的 chunk 记录累加进 agg（纯函数，可离线单测）。"""
    if not records:
        return
    agg.docs += 1
    agg.chunks += len(records)
    parents = _parent_seqs(records)

    unit_chars = 0
    for r in records:
        seq = r["seq"]
        ctype = r.get("type", "text")
        tok = int(r.get("token_count", 0))
        text = r.get("text", "")
        agg.type_counts[ctype] = agg.type_counts.get(ctype, 0) + 1

        if seq in parents:
            agg.parents += 1
            continue  # parent 仅回填，不计入检索单元指标

        # 检索单元
        agg.units += 1
        agg.unit_tokens.append(tok)
        unit_chars += len(text)
        if tok > HUGE_TOKENS:
            agg.huge_units += 1
        if ctype == "text":
            agg.text_units += 1
            if tok < TINY_TOKENS:
                agg.tiny_units += 1
            if text.rstrip().endswith(tuple(_SENTENCE_ENDERS)):
                agg.clean_cut_units += 1

    if content_len > 0:
        ratio = unit_chars / content_len
        agg.coverage_ratios.append(ratio)
        if ratio < COVERAGE_FLOOR:
            agg.low_coverage_docs += 1


def _pct(n: int, d: int) -> str:
    return f"{n / d:.1%}" if d else "n/a"


def _stats(vals: list[int]) -> tuple[int, int, int, int]:
    """返回 (中位, p90, min, max)。空则全 0。"""
    if not vals:
        return (0, 0, 0, 0)
    s = sorted(vals)
    med = s[len(s) // 2]
    p90 = s[min(len(s) - 1, int(len(s) * 0.9))]
    return (med, p90, s[0], s[-1])


def _histogram(vals: list[int]) -> str:
    buckets = [(0, 50), (50, 200), (200, 512), (512, 1024), (1024, 10**9)]
    labels = ["<50", "50-200", "200-512", "512-1024", ">1024"]
    counts = [0] * len(buckets)
    for v in vals:
        for i, (lo, hi) in enumerate(buckets):
            if lo <= v < hi:
                counts[i] += 1
                break
    total = len(vals) or 1
    return "  ".join(f"{lab}:{c}({c / total:.0%})" for lab, c in zip(labels, counts, strict=False))


def report(agg: QualityAgg, title: str) -> list[str]:
    med, p90, mn, mx = _stats(agg.unit_tokens)
    avg_cov = sum(agg.coverage_ratios) / len(agg.coverage_ratios) if agg.coverage_ratios else 0.0
    lines = [
        f"── {title} ──",
        f"文档={agg.docs}  chunk={agg.chunks}  仅回填parent={agg.parents}  检索单元={agg.units}",
        f"类型分布={agg.type_counts}",
        f"检索单元 token: 中位={med} p90={p90} min={mn} max={mx}",
        f"  直方图: {_histogram(agg.unit_tokens)}",
        f"碎块率(text<{TINY_TOKENS}tok)={_pct(agg.tiny_units, agg.text_units)}  "
        f"超大率(>{HUGE_TOKENS})={_pct(agg.huge_units, agg.units)}",
        f"切口整齐率(text以句末收尾)={_pct(agg.clean_cut_units, agg.text_units)}",
        f"覆盖率(检索单元字符/content.md): 均值={avg_cov:.2f}  "
        f"疑似丢内容(<{COVERAGE_FLOOR})={agg.low_coverage_docs}篇",
        "",
    ]
    return lines


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="chunk 质量探针（内在代理指标）")
    p.add_argument("--source", type=str, help="只测某来源")
    p.add_argument("--limit", type=int, help="最多测多少篇")
    args = p.parse_args(argv)

    from sqlalchemy import create_engine, select
    from sqlalchemy.orm import sessionmaker

    from ingest.config import get_settings
    from ingest.models import Document
    from parse.storage import MinioParsedStorage

    settings = get_settings()
    session = sessionmaker(bind=create_engine(settings.database_url, future=True), future=True)()
    storage = MinioParsedStorage(settings)

    try:
        stmt = select(Document.doc_id, Document.source).where(Document.status == "chunked")
        if args.source:
            stmt = stmt.where(Document.source == args.source)
        if args.limit:
            stmt = stmt.limit(args.limit)
        rows = session.execute(stmt).all()
        if not rows:
            print("无已切分文档；先 python -m chunk.cli --batch")
            return 0

        overall = QualityAgg()
        by_source: dict[str, QualityAgg] = {}
        for doc_id, source in rows:
            records = storage.read_chunks(doc_id)
            content_len = len(storage.read_content_md(doc_id))
            accumulate(overall, records, content_len)
            accumulate(by_source.setdefault(source, QualityAgg()), records, content_len)

        out: list[str] = [
            "",
            "=" * 64,
            "chunk 质量体检（内在代理，终审看 M4 recall/MRR）",
            "=" * 64,
            "",
        ]
        out += report(overall, "全局")
        for src in sorted(by_source):
            out += report(by_source[src], f"来源={src}")
        print("\n".join(out))
        return 0
    finally:
        session.close()


if __name__ == "__main__":
    sys.exit(main())
