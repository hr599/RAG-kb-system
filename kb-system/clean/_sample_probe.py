"""清洗效果抽样探针（实跑前/实跑，per-source 看效果）。

对每个来源取 N 份已解析未清洗文档，跑真实清洗规则集，打印 before/after 摘要 +
截断的 unified diff。默认 dry-run（在内存跑规则、不写回 MinIO/DB），加 --commit 才真正
落库（走 clean_document，写回 content.md + 置 cleaning_flags，幂等）。

用法（从宿主机跑，PG/MinIO 走 localhost 映射端口）：
    DATABASE_URL='postgresql+psycopg://kb:change-me@localhost:5432/kb' \
    MINIO_ENDPOINT=localhost:9000 \
    python -m clean._sample_probe --per-source 2
    # 看着满意后：追加 --commit 真正落库

只读 dry-run 不改任何状态，可反复跑。
"""

from __future__ import annotations

import argparse
import difflib
from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from clean import rules
from clean.pipeline import _min_chars_for_source, _rules_for_source, clean_document
from ingest.config import get_settings
from ingest.db import get_sessionmaker
from ingest.models import Document
from parse.storage import MinioParsedStorage

DEFAULT_SOURCES = ["cninfo", "arxiv", "github", "office_synth"]

_FLAG_NAMES = {
    rules.FLAG_HEADER_FOOTER: "HEADER_FOOTER",
    rules.FLAG_GARBLED: "GARBLED",
    rules.FLAG_EMPTY_BLOCK: "EMPTY_BLOCK",
    rules.FLAG_DEDUP_KEEP: "DEDUP_KEEP",
    rules.FLAG_CLEANED: "CLEANED",
}


def _decode_flags(flags: int) -> str:
    names = [name for bit, name in _FLAG_NAMES.items() if flags & bit]
    return "|".join(names) if names else "(none)"


def _pick_docs(session: Session, source: str, n: int) -> list[Document]:
    stmt = (
        select(Document)
        .where(Document.source == source)
        .where(Document.status.in_(("parsed", "chunked", "indexed")))
        .where(Document.cleaning_flags.op("&")(rules.FLAG_CLEANED) == 0)
        .limit(n)
    )
    return list(session.scalars(stmt))


def _run_rules_in_memory(source: str, md: str, default_min: int) -> tuple[str, list[rules.RuleStats], bool]:
    """按来源规则集在内存跑一遍（dry-run），返回 (cleaned_md, stats, discarded)。"""
    out = md
    stats: list[rules.RuleStats] = []
    for fn in _rules_for_source(source):
        out, st = fn(out)
        stats.append(st)
    discarded = rules.is_too_short(out, min_chars=_min_chars_for_source(source, default_min))
    return out, stats, discarded


def _print_diff(before: str, after: str, max_lines: int) -> None:
    if before == after:
        print("    · 内容无变化")
        return
    diff = difflib.unified_diff(
        before.splitlines(), after.splitlines(), lineterm="", n=1, fromfile="before", tofile="after"
    )
    shown = 0
    for line in diff:
        if line.startswith(("---", "+++", "@@")):
            continue
        if not (line.startswith(("+", "-"))):
            continue
        # 截断超长行（财报表格行可能很长）
        disp = line if len(line) <= 120 else line[:117] + "…"
        print(f"    {disp}")
        shown += 1
        if shown >= max_lines:
            print(f"    …（diff 截断，仅示前 {max_lines} 处改动）")
            break


def _report_one(doc: Document, before: str, after: str, stats: list[rules.RuleStats], discarded: bool, max_diff: int) -> None:
    b_lines, a_lines = before.count("\n") + 1, after.count("\n") + 1
    flags = 0
    fired = []
    for st in stats:
        if st.changed:
            flags |= st.flag
            fired.append(f"{st.rule_name}(-{st.removed_lines}行/-{st.removed_chars}字)")
    print(f"  ── [{doc.source}] {doc.doc_id} ────────────────────")
    print(f"    行数 {b_lines} → {a_lines}   字符 {len(before)} → {len(after)}   flags={_decode_flags(flags | rules.FLAG_CLEANED)}")
    print(f"    命中规则: {', '.join(fired) if fired else '(无规则改动)'}")
    if discarded:
        print("    ⚠ 判定过短 → 将被丢弃（cleaning_discards）")
    _print_diff(before, after, max_diff)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="清洗效果抽样探针")
    parser.add_argument("--per-source", type=int, default=2, help="每来源取几份（默认2）")
    parser.add_argument("--sources", nargs="*", default=DEFAULT_SOURCES, help="来源列表")
    parser.add_argument("--max-diff", type=int, default=25, help="每份最多显示的 diff 改动行数")
    parser.add_argument("--commit", action="store_true", help="真正落库（默认 dry-run 不写回）")
    parser.add_argument("--doc-id", type=UUID, help="只跑指定单份（覆盖 per-source/sources）")
    args = parser.parse_args(argv)

    settings = get_settings()
    session = get_sessionmaker()()
    storage = MinioParsedStorage(settings)

    mode = "COMMIT（真实落库）" if args.commit else "DRY-RUN（只读预览，不写回）"
    print(f"═══ 清洗抽样探针 · {mode} ═══\n")

    try:
        if args.doc_id:
            doc = session.get(Document, args.doc_id)
            docs = [doc] if doc else []
        else:
            docs = []
            for src in args.sources:
                docs.extend(_pick_docs(session, src, args.per_source))

        if not docs:
            print("无可清洗样本（可能都已清洗，或来源无 parsed 文档）")
            return 0

        for doc in docs:
            before = storage.read_content_md(doc.doc_id)
            if not before:
                print(f"  ── [{doc.source}] {doc.doc_id}：content.md 为空/缺失，跳过预览")
                continue
            if args.commit:
                r = clean_document(session=session, storage=storage, doc_id=doc.doc_id)
                session.commit()
                after = storage.read_content_md(doc.doc_id)
                _report_one(doc, before, after, r.rule_stats, r.discarded, args.max_diff)
            else:
                after, stats, discarded = _run_rules_in_memory(
                    doc.source, before, rules.MIN_CONTENT_CHARS
                )
                _report_one(doc, before, after, stats, discarded, args.max_diff)
            print()
        return 0
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
