"""从真实索引数据抽样构造 smoke golden 集（M4 Phase 1 度量接线）。

方法：跨来源抽样已索引 chunk，取其中一段显著文本作 query，gold = 该 chunk 所属 doc/chunk。
**这是抽取式易查询（query 是 chunk 内子串）——只验检索管线连通，非语义难例。**
真正的 300 全量 golden（RAGAS 合成 + 人工校对 + 改写/多跳/拒答专项）留后续阶段。

用法（真跑需 PG + MinIO）：
    python -m eval._build_smoke --per-source 6 --out eval/golden/smoke.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

from sqlalchemy import select

from ingest.config import get_settings
from ingest.models import Chunk, Document

logger = logging.getLogger(__name__)

_SOURCES = ["cninfo", "arxiv", "github", "office_synth"]
# 抽 query 短语：去面包屑/markdown 记号后，取首个 8–40 字的实义中文/文本行
_CLEAN = re.compile(r"^[#>\s|*`-]+")


def _query_from_text(text: str) -> str | None:
    for raw in text.splitlines():
        line = _CLEAN.sub("", raw).strip()
        # 跳过表格分隔、纯符号、太短/太长
        if 8 <= len(line) <= 40 and re.search(r"[一-鿿A-Za-z]", line):
            return line
    return None


def build(per_source: int) -> list[dict]:
    from ingest.db import get_sessionmaker
    from parse.storage import MinioParsedStorage

    settings = get_settings()
    storage = MinioParsedStorage(settings)
    session = get_sessionmaker()()
    out: list[dict] = []
    qid = 0
    try:
        for source in _SOURCES:
            # 取该来源若干已索引、当前版本、可索引的 text chunk
            doc_ids = list(
                session.scalars(
                    select(Document.doc_id)
                    .where(Document.source == source, Document.is_current == True)  # noqa: E712
                    .where(Document.status == "indexed")
                    .limit(per_source * 3)
                )
            )
            picked = 0
            for did in doc_ids:
                if picked >= per_source:
                    break
                text_map = {r["seq"]: r for r in storage.read_chunks(did)}
                chunk = session.scalar(
                    select(Chunk)
                    .where(
                        Chunk.doc_id == did,
                        Chunk.is_parent == False,  # noqa: E712
                        Chunk.is_duplicate == False,  # noqa: E712
                        Chunk.chunk_type == "text",
                    )
                    .order_by(Chunk.seq)
                    .limit(1)
                )
                if chunk is None:
                    continue
                rec = text_map.get(chunk.seq)
                if not rec:
                    continue
                query = _query_from_text(rec.get("text", ""))
                if not query:
                    continue
                qid += 1
                out.append(
                    {
                        "qid": f"smoke-{qid:03d}",
                        "query": query,
                        "gold_doc_ids": [str(did)],
                        "gold_chunk_ids": [str(chunk.chunk_id)],
                        "source": source,
                        "type": "extracted-phrase",
                    }
                )
                picked += 1
    finally:
        session.close()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="构造 smoke golden 集（抽取式）")
    parser.add_argument("--per-source", type=int, default=6, help="每来源抽样条数")
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / "golden" / "smoke.jsonl"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    rows = build(args.per_source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    logger.info("写入 %d 条 smoke QA → %s", len(rows), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
