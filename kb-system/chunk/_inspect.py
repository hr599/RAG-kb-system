"""chunk 人工查看器 —— 把某文档的切分结果以 parent-child 树形打印，肉眼验效果。

连本机 PG + MinIO（走映射端口），读 chunks 表 + parsed/{doc_id}/chunks.jsonl。

用法（先设两个环境变量指向映射端口）：
    export DATABASE_URL="postgresql+psycopg://kb:change-me@localhost:5432/kb"
    export MINIO_ENDPOINT="localhost:9000"

    # 列出已切分文档（按来源，带 chunk 数）
    python -m chunk._inspect --list
    python -m chunk._inspect --list --source cninfo

    # 看某来源第一篇已切分文档的切分树
    python -m chunk._inspect --source cninfo

    # 看指定文档
    python -m chunk._inspect --doc-id <UUID>

    # 打印完整 chunk 文本（默认每块截断 200 字符）
    python -m chunk._inspect --doc-id <UUID> --full

    # 导出为可读 markdown（用编辑器打开对照）
    python -m chunk._inspect --doc-id <UUID> --export chunks_view.md
"""

from __future__ import annotations

import argparse
import sys
from uuid import UUID

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

from ingest.config import get_settings
from ingest.models import Chunk, Document
from parse.storage import MinioParsedStorage

_TYPE_ICON = {"text": "📄", "table": "▦ ", "figure": "🖼 ", "code": "‹›"}


def _preview(text: str, full: bool, width: int = 200) -> str:
    text = text.replace("\n", "↵ ")
    if full or len(text) <= width:
        return text
    return text[:width] + f" …(+{len(text) - width}字)"


def _list_docs(session, source: str | None) -> int:
    stmt = (
        select(Document.doc_id, Document.source, func.count(Chunk.chunk_id))
        .join(Chunk, Chunk.doc_id == Document.doc_id)
        .where(Document.status == "chunked")
        .group_by(Document.doc_id, Document.source)
    )
    if source:
        stmt = stmt.where(Document.source == source)
    rows = session.execute(stmt.order_by(func.count(Chunk.chunk_id).desc())).all()
    if not rows:
        print("无已切分文档（先跑 python -m chunk.cli --batch --source <src> --limit N）")
        return 0
    print(f"{'doc_id':<38}{'来源':<14}{'chunk数':>8}")
    print("-" * 60)
    for doc_id, src, cnt in rows:
        print(f"{str(doc_id):<38}{src:<14}{cnt:>8}")
    print(f"\n共 {len(rows)} 篇已切分。用 --doc-id 看某篇切分树。")
    return 0


def _render_tree(session, storage, doc_id: UUID, full: bool) -> list[str]:
    doc = session.get(Document, doc_id)
    if doc is None:
        return [f"文档 {doc_id} 不存在"]

    chunks = list(session.scalars(select(Chunk).where(Chunk.doc_id == doc_id).order_by(Chunk.seq)))
    if not chunks:
        return [f"文档 {doc_id}（{doc.source}）无 chunk（status={doc.status}）"]

    # seq → text（从 chunks.jsonl）
    text_by_seq = {r["seq"]: r.get("text", "") for r in storage.read_chunks(doc_id)}

    # 统计
    from collections import Counter

    types = Counter(c.chunk_type for c in chunks)
    dup = sum(1 for c in chunks if c.is_duplicate)
    parents = sum(1 for c in chunks if c.parent_chunk_id is None)

    lines = [
        f"# 文档 {doc_id}",
        f"来源={doc.source}  status={doc.status}  chunk 总数={len(chunks)}",
        f"类型分布={dict(types)}  顶层块={parents}  子块={len(chunks) - parents}  近重复标记={dup}",
        "",
    ]

    # seq → chunk（建 parent 引用）
    by_id = {c.chunk_id: c for c in chunks}
    for c in chunks:
        is_child = c.parent_chunk_id is not None
        indent = "    └─ " if is_child else ""
        icon = _TYPE_ICON.get(c.chunk_type, "? ")
        dup_tag = " [DUP]" if c.is_duplicate else ""
        head = f"{indent}{icon} seq={c.seq} type={c.chunk_type} tok={c.token_count}{dup_tag}"
        if is_child and c.parent_chunk_id in by_id:
            head += f" (parent seq={by_id[c.parent_chunk_id].seq})"
        lines.append(head)
        body = _preview(text_by_seq.get(c.seq, ""), full)
        lines.append(("       " if is_child else "  ") + body)
        lines.append("")
    return lines


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="chunk 人工查看器")
    p.add_argument("--doc-id", type=UUID)
    p.add_argument("--source", type=str)
    p.add_argument("--list", action="store_true", help="列出已切分文档")
    p.add_argument("--full", action="store_true", help="打印完整 chunk 文本（不截断）")
    p.add_argument("--export", type=str, help="导出为 markdown 文件")
    args = p.parse_args(argv)

    settings = get_settings()
    session = sessionmaker(bind=create_engine(settings.database_url, future=True), future=True)()
    storage = MinioParsedStorage(settings)
    try:
        if args.list:
            return _list_docs(session, args.source)

        doc_id = args.doc_id
        if doc_id is None:
            # 未指定 → 取该来源（或全部）第一篇已切分文档
            stmt = select(Document.doc_id).where(Document.status == "chunked")
            if args.source:
                stmt = stmt.where(Document.source == args.source)
            doc_id = session.scalar(stmt.limit(1))
            if doc_id is None:
                print("无已切分文档；先 python -m chunk.cli --batch --source <src> --limit N")
                return 0
            print(f"（未指定 --doc-id，取第一篇：{doc_id}）\n")

        lines = _render_tree(session, storage, doc_id, args.full)
        text = "\n".join(lines)
        if args.export:
            from pathlib import Path

            Path(args.export).write_text(text, encoding="utf-8")
            print(f"已导出 {args.export}（{len(lines)} 行）")
        else:
            print(text)
        return 0
    finally:
        session.close()


if __name__ == "__main__":
    sys.exit(main())
