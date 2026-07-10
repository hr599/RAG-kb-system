"""打样:在真实 cninfo 财报上跑 PyMuPDF find_tables(),评估表格还原质量。
不改生产代码,只探质量。用法: python -m parse._table_probe <doc_id> [max_tables]
"""
from __future__ import annotations

import sys
from uuid import UUID

import fitz
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from ingest.config import get_settings
from ingest.models import Document
from ingest.storage import raw_object_key
from parse.storage import MinioParsedStorage


def table_to_markdown(tab) -> str:
    """把 fitz Table 转 markdown（None 单元格→空，换行→空格）。"""
    rows = tab.extract()
    if not rows:
        return ""
    out = []
    for i, row in enumerate(rows):
        cells = [(str(c).replace("\n", " ").strip() if c is not None else "") for c in row]
        out.append("| " + " | ".join(cells) + " |")
        if i == 0:
            out.append("| " + " | ".join(["---"] * len(cells)) + " |")
    return "\n".join(out)


def main() -> int:
    doc_id = UUID(sys.argv[1])
    max_tables = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    s = get_settings()
    Se = sessionmaker(bind=create_engine(s.database_url, future=True), future=True)()
    st = MinioParsedStorage(s)
    doc = Se.get(Document, doc_id)
    raw = st.read_raw_by_key(raw_object_key("cninfo", doc.sha256, "pdf"))
    print(f"doc={doc_id} sha={doc.sha256[:12]} raw={len(raw)}B")

    pdf = fitz.open(stream=raw, filetype="pdf")
    page_count = pdf.page_count
    total_tables = 0
    pages_with_tables = 0
    shown = 0
    fin_kw = ("营业收入", "净利润", "现金流量")
    for pno in range(page_count):
        page = pdf.load_page(pno)
        tabs = list(page.find_tables().tables)
        if tabs:
            pages_with_tables += 1
            total_tables += len(tabs)
            for tab in tabs:
                md = table_to_markdown(tab)
                # 只展示财务表(含关键词),这是被拍平最严重、也最重要的
                if shown < max_tables and any(k in md for k in fin_kw):
                    print(f"\n===== 页{pno} 财务表 rows={tab.row_count} cols={tab.col_count} =====")
                    print(md[:1800])
                    shown += 1
    pdf.close()
    print(f"\n=== 汇总: 共{page_count}页, 含表页={pages_with_tables}, 检出表格={total_tables} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
