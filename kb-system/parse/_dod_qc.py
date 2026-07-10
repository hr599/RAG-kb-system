"""M2 解析达产 DoD 抽检:跨来源抽样,算可读率/表格还原/标题层级代理指标。

DoD(v2 §13 / 设计文档 §5.7):
    - ≥97% 解析成功
    - 抽检 200 篇正文可读率 ≥95%
    - 表格还原 ≥85%
    - 标题层级 ≥90%
    - 全部失败件有错误分类

用法: python -m parse._dod_qc [每源抽样数=50]
"""
from __future__ import annotations

import random
import re
import sys

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

from ingest.config import get_settings
from ingest.models import Document, ParseFailure
from parse.storage import MinioParsedStorage

GARBLE = re.compile(r"[�\x00-\x08\x0b\x0c\x0e-\x1f]")
# "正文实义字符":CJK + 字母数字(用于判断文档是否真有内容,非空/非纯符号)
READABLE = re.compile(r"[一-鿿A-Za-z0-9]")
# "合法字符":实义字符 + 中英文标点 + markdown 结构符 + 空白。
# 可读率真正要测的是"是否乱码/通顺",不是 CJK 密度——中文标点、表格 | 都是合法的。
LEGIT = re.compile(
    r"[一-鿿A-Za-z0-9\s，。、；：？！（）【】《》“”‘’—…～·%°"
    r"!?%.,;:()\[\]{}<>|#*\-_/\\+=&@\"'`$^~]"
)
HEADING = re.compile(r"^#{1,3}\s", re.M)
TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$", re.M)
TABLE_SEP = re.compile(r"^\s*\|\s*---", re.M)
HTML_TABLE = re.compile(r"<table")


def assess(md: str) -> dict:
    n = len(md)
    if n == 0:
        return {"empty": True}
    garble = len(GARBLE.findall(md))
    readable = len(READABLE.findall(md))
    legit = len(LEGIT.findall(md))
    return {
        "empty": False,
        "chars": n,
        "garble_ratio": garble / n,
        "readable_ratio": readable / n,  # 实义字符占比(判非空)
        "legit_ratio": legit / n,  # 合法字符占比(判非乱码)
        "headings": len(HEADING.findall(md)),
        "table_rows": len(TABLE_ROW.findall(md)),
        "tables": len(TABLE_SEP.findall(md)) + len(HTML_TABLE.findall(md)),
    }


def main() -> int:
    per = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    s = get_settings()
    Se = sessionmaker(bind=create_engine(s.database_url, future=True), future=True)()
    st = MinioParsedStorage(s)

    # 1. 解析成功率 + 失败分类
    total = Se.scalar(select(func.count()).select_from(Document))
    parsed = Se.scalar(select(func.count()).where(Document.status == "parsed"))
    failed = Se.scalar(select(func.count()).where(Document.status == "failed"))
    fail_unclassified = Se.scalar(
        select(func.count())
        .select_from(Document)
        .outerjoin(ParseFailure, ParseFailure.doc_id == Document.doc_id)
        .where(Document.status == "failed", ParseFailure.doc_id.is_(None))
    )
    print("=" * 64)
    print(f"解析成功率: {parsed}/{total} = {parsed / total:.1%}  (失败 {failed}, 门禁 ≥97%)")
    print(f"失败件无分类: {fail_unclassified}  (门禁 =0)")
    print("=" * 64)

    # 2. 跨来源抽样质量
    sources = ["cninfo", "arxiv", "github", "office_synth"]
    readable_ok = 0
    heading_ok = 0
    n_sampled = 0
    # 表格还原:只在"应有表"的来源上评(cninfo/arxiv/office_synth)
    table_docs = 0
    table_restored = 0
    print(f"\n{'来源':<14}{'抽样':>5}{'可读率≥95%':>11}{'含H1-3':>8}{'均标题':>7}{'含表格':>7}")
    for src in sources:
        ids = list(
            Se.scalars(select(Document.doc_id).where(Document.source == src, Document.status == "parsed"))
        )
        if not ids:
            continue
        random.seed(hash(src) % 10000)
        sample = random.sample(ids, min(per, len(ids)))
        s_read = s_head = s_tbl = 0
        head_sum = 0
        for did in sample:
            a = assess(st.read_content_md(did))
            if a["empty"]:
                continue
            n_sampled += 1
            # 可读:合法字符占比≥98%(几乎无乱码)且有实义内容(实义字符>30%)
            if a["legit_ratio"] >= 0.98 and a["readable_ratio"] > 0.3:
                readable_ok += 1
                s_read += 1
            if a["headings"] > 0:
                heading_ok += 1
                s_head += 1
            head_sum += a["headings"]
            # 表格还原只在 cninfo 上评:年报几乎必有表,是"应还原表"的确定集合;
            # arxiv 论文很多本就无表,纳入分母会稀释(见单独 arxiv 含表列)
            if a["tables"] > 0:
                s_tbl += 1
            if src == "cninfo":
                table_docs += 1
                if a["tables"] > 0:
                    table_restored += 1
        ns = len(sample)
        print(
            f"{src:<14}{ns:>5}{s_read / ns:>10.0%}{s_head:>8}{head_sum / ns:>7.0f}{s_tbl:>7}"
        )

    print("\n" + "=" * 64)
    print(f"可读率(代理): {readable_ok}/{n_sampled} = {readable_ok / n_sampled:.1%}  (门禁 ≥95%)")
    print(f"标题层级: {heading_ok}/{n_sampled} = {heading_ok / n_sampled:.1%}  (门禁 ≥90%)")
    if table_docs:
        print(
            f"表格还原(仅cninfo,年报必有表): {table_restored}/{table_docs} = "
            f"{table_restored / table_docs:.1%}  (门禁 ≥85%)"
        )
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
