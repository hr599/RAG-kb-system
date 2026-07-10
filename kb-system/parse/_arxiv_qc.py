"""arxiv 解析质量抽检(临时脚本)。看公式保真/标题/表格/乱码。"""
from __future__ import annotations

import random
import re
import sys
from uuid import UUID

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from ingest.config import get_settings
from ingest.models import Document
from parse.storage import MinioParsedStorage, parsed_object_key

FRAC = "\\frac"
BEGIN = re.compile(r"\\begin\{(equation|align|array|matrix|cases)")
INLINE = re.compile(r"(?<!\$)\$(?!\$)[^$\n]{1,200}?\$")
DISP = re.compile(r"\$\$|\\\[")
SUBSUP = re.compile(r"[\^_]\{|[\^_][A-Za-z0-9]")
GARBLE = re.compile(r"[�\x00-\x08]")
GREEK = re.compile(r"[Ͱ-Ͽ]")


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    dump = sys.argv[2] if len(sys.argv) > 2 else None
    s = get_settings()
    eng = create_engine(s.database_url, future=True)
    Se = sessionmaker(bind=eng, future=True)()
    st = MinioParsedStorage(s)
    st._ensure_init()

    if dump:
        md = st.read_content_md(UUID(dump))
        print(md)
        return 0

    ids = list(
        Se.scalars(
            select(Document.doc_id).where(
                Document.source == "arxiv", Document.status == "parsed"
            )
        )
    )
    random.seed(3)
    sample = random.sample(ids, min(n, len(ids)))
    header = ["doc", "chars", "heads", "inline$", "disp", "frac", "subsup", "greek", "table", "imgs", "garble"]
    print("  ".join(f"{h:>8}" for h in header))
    agg_garble = 0
    for did in sample:
        md = st.read_content_md(did)
        heads = len(re.findall(r"^#{1,6}\s", md, re.M))
        inline = len(INLINE.findall(md))
        disp = len(DISP.findall(md)) + len(BEGIN.findall(md))
        frac = md.count(FRAC)
        subsup = len(SUBSUP.findall(md))
        greek = len(GREEK.findall(md))
        tbl = md.count("<table") + len(re.findall(r"^\|.*\|", md, re.M))
        imgs = len(
            list(
                st._client.list_objects(
                    st._bucket_parsed, prefix=parsed_object_key(did, "assets/"), recursive=True
                )
            )
        )
        garble = len(GARBLE.findall(md))
        agg_garble += garble
        row = [str(did)[:8], len(md), heads, inline, disp, frac, subsup, greek, tbl, imgs, garble]
        print("  ".join(f"{str(c):>8}" for c in row))
    print(f"\n合计乱码字符: {agg_garble}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
