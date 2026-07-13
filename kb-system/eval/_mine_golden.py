"""语料挖掘：抽取式 golden 主集构建（Tier 2 确定性核心，progress §5.28/§5.29）。

**非循环 gold**：query 从已知 chunk 的文本里抽取，gold = 该 chunk 的 doc_id/chunk_id
（来源已知，独立于检索）。**绝不按"检索能否命中"过滤 query**——那会使 recall 恒 ~100%
（系统给自己判卷），失去门禁意义。抽取出处即 gold，检索质量由 run_eval 独立度量。

仅生成 navigation / information / table 三类（零 LLM、确定性、可离线单测）。
semantic（改写去词汇重合）+ refusal-trap（造似真无）需 LLM + 人工判真伪，留后续 LLM 步。

用法（连本机映射端口，需栈在线）：
    python -m eval._mine_golden --out eval/golden/main.jsonl \
        --n-navigation 90 --n-information 150 --n-table 40

schema 对齐 ANNOTATION_GUIDE.md / smoke.jsonl：
    {qid, query, gold_doc_ids, gold_chunk_ids, source, type}
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
from collections.abc import Sequence
from pathlib import Path

from eval._build_golden import _SOURCE_RATIO  # 复用分层配比（设计 §8.1），避免拷贝漂移

logger = logging.getLogger(__name__)

_OUT_DEFAULT = Path(__file__).parent / "golden" / "main.jsonl"

# query 长度护栏：太短不 distinctive、太长伤 embedding/BM25
_MIN_QUERY_LEN = 10
_MAX_QUERY_LEN = 80

# markdown 标题 / 中文条款序号 / 数字序号：这些是结构行，不宜作 information 查询正文
_HEADING_RE = re.compile(r"^\s*(#{1,6}\s|第[一二三四五六七八九十百]+[章节条]|\d+[、.．]\s*)")
_DIGIT_RE = re.compile(r"\d")
# 至少含一个 CJK 或拉丁词字符（排除纯符号/表格分隔行）
_CONTENT_RE = re.compile(r"[一-鿿A-Za-z]")


def _clean_line(line: str) -> str:
    """去 markdown 标题符/前后空白，折叠内部多空白。"""
    line = re.sub(r"^\s*#{1,6}\s*", "", line)
    return re.sub(r"\s+", " ", line).strip()


_CJK_WRAP_RE = re.compile(r"(?<=[一-鿿])\n(?=[一-鿿])")


def _candidate_segments(text: str) -> list[tuple[str, bool]]:
    """把 chunk 文本切成候选句段，返回 (句段, 是否完整句)。

    PDF 抽取常在句中硬换行（`\n`），直接按行切会得断词碎片（"值税小规模..."从"增值税"断）。
    故先按空行分段，段内把 CJK-CJK 换行接上（无空格）、其余换行折空格，再按 中文句号 切句。
    **完整句**：源文中确以 `。` 结尾的句段（段末未收尾的残片 complete=False）——chunk 边界会切断
    句子致段首/段尾为残句，信息型查询应优先取完整句避免 mid-word 碎片。
    """
    segments: list[tuple[str, bool]] = []
    for para in re.split(r"\n\s*\n", text):
        para = _CJK_WRAP_RE.sub("", para)  # CJK 行间换行 → 接上
        para = re.sub(r"\s*\n\s*", " ", para).strip()  # 其余换行 → 空格
        if not para:
            continue
        pieces = para.split("。")
        ended = para.endswith("。")
        for i, piece in enumerate(pieces):
            piece = piece.strip()
            if not piece:
                continue
            # 非最后一片必以 。 收尾（完整）；最后一片仅当整段以 。 结尾才完整
            complete = (i < len(pieces) - 1) or ended
            segments.append((piece, complete))
    return segments


def is_heading(line: str) -> bool:
    """结构行（markdown 标题 / 章节条 / 数字序号开头）。"""
    return bool(_HEADING_RE.match(line))


_MAX_TITLE_HEADINGS = 8  # 只在文档顶部若干 H1 里找标题（标题总在开头，避免选到正文长标题）


def extract_title_from_content_md(md: str) -> str | None:
    """导航型（首选）：从 content.md 顶部的 H1 里取最长者作文档标题（gold=doc）。

    最长 H1 ≈ 最 distinctive（cninfo 顶部 H1 有 公司全名/股票代码/"年度报告"，最长者=公司全名，
    唯一可定位该 doc；arxiv=论文标题；office_synth=制度名）。避免选到样板短标题（"年度报告"）
    或股票代码。只看顶部 _MAX_TITLE_HEADINGS 个 H1，防选到正文里的长标题。无合规 H1 返回 None。
    """
    h1s: list[str] = []
    for raw_line in md.splitlines():
        if raw_line.lstrip().startswith("# "):
            h1s.append(_clean_line(raw_line))
            if len(h1s) >= _MAX_TITLE_HEADINGS:
                break
    cands = [h for h in h1s if _CONTENT_RE.search(h) and 4 <= len(h) <= _MAX_QUERY_LEN]
    if not cands:
        return None
    return max(cands, key=len)


def extract_navigation_query(first_chunk_text: str) -> str | None:
    """导航型（兜底）：content.md 无合规 H1 时，取首个 chunk 的首个有内容行。

    首 chunk 首行有时是标题；但许多 doc 的最小 indexable seq 已在正文（标题在被排除的 parent），
    故此为兜底，首选 extract_title_from_content_md。返回 None 表示无合适标题。
    """
    for raw_line in first_chunk_text.splitlines():
        line = _clean_line(raw_line)
        if not line or not _CONTENT_RE.search(line):
            continue
        if len(line) < 4:
            continue
        return line[:_MAX_QUERY_LEN]
    return None


def extract_information_query(text: str) -> str | None:
    """信息型：优先「完整句」中含数字的最长者（确定性；gold=chunk）。

    评分键 (complete, has_digit, length) 降序：完整句 > 残片、含数字（distinctive）> 无、更长 > 更短。
    过滤：长度 [_MIN_QUERY_LEN, _MAX_QUERY_LEN]、非结构行、含实义字符、不含残留 markdown 标记（#）。
    """
    best: str | None = None
    best_key = (-1, -1, -1)  # (complete, has_digit, length)
    for seg, complete in _candidate_segments(text):
        if is_heading(seg) or not _CONTENT_RE.search(seg):
            continue
        if "#" in seg:  # 残留 markdown 标记（如 chunk 内联 "## 72"）→ 跳过
            continue
        if not (_MIN_QUERY_LEN <= len(seg) <= _MAX_QUERY_LEN):
            continue
        key = (1 if complete else 0, 1 if _DIGIT_RE.search(seg) else 0, len(seg))
        if key > best_key:
            best_key = key
            best = seg
    return best


def extract_table_query(text: str) -> str | None:
    """表格型：取表格里含数字的最长行（表头+数据；gold=table chunk）。

    表格 chunk 文本是逐行的表内容；含数字的行最能定位到具体财务表。
    """
    best: str | None = None
    best_len = -1
    for raw_line in text.splitlines():
        line = _clean_line(raw_line)
        # 去表格竖线分隔，保留单元格内容
        line = re.sub(r"\s*\|\s*", " ", line).strip()
        if not _CONTENT_RE.search(line) or not _DIGIT_RE.search(line):
            continue
        if not (_MIN_QUERY_LEN <= len(line) <= _MAX_QUERY_LEN):
            continue
        if len(line) > best_len:
            best_len = len(line)
            best = line
    return best


def allocate_by_source(total: int, available: dict[str, int]) -> dict[str, int]:
    """按 _SOURCE_RATIO 把 total 拆到各源，截断到各源可用数。

    round 独立舍入，和可能与 total 差 ±1~2（对门禁样本量影响可忽略）。
    """
    alloc: dict[str, int] = {}
    for src, ratio in _SOURCE_RATIO.items():
        quota = round(total * ratio)
        alloc[src] = max(0, min(quota, available.get(src, 0)))
    return alloc


def _make_row(
    qid: str, query: str, doc_id: str, chunk_id: str | None, source: str, qtype: str
) -> dict:
    """构造一行 golden（schema 对齐 ANNOTATION_GUIDE / smoke）。"""
    return {
        "qid": qid,
        "query": query,
        "gold_doc_ids": [doc_id],
        "gold_chunk_ids": [chunk_id] if chunk_id else [],
        "source": source,
        "type": qtype,
    }


# ────────────────────────── 数据访问（需栈在线）──────────────────────────


def _indexable_by_source(session, source: str):  # type: ignore[no-untyped-def]
    """取某源全部 indexable chunk 的 (chunk_id, doc_id, seq, chunk_type)。

    索引口径（§7.5 R4）：is_current AND indexed_at IS NOT NULL AND NOT is_parent
    AND NOT is_duplicate AND chunk_type != 'figure'。
    """
    from sqlalchemy import select

    from ingest.models import Chunk, Document

    stmt = (
        select(Chunk.chunk_id, Chunk.doc_id, Chunk.seq, Chunk.chunk_type)
        .join(Document, Document.doc_id == Chunk.doc_id)
        .where(
            Document.source == source,
            Document.is_current.is_(True),
            Chunk.indexed_at.isnot(None),
            Chunk.is_parent.is_(False),
            Chunk.is_duplicate.is_(False),
            Chunk.chunk_type != "figure",
        )
        # 稳定排序：PG 无 ORDER BY 时行序不保证，会使后续 seeded shuffle 不可复现（审视 B2）
        .order_by(Chunk.chunk_id)
    )
    return session.execute(stmt).all()


def mine(  # type: ignore[no-untyped-def]
    session,
    storage,
    *,
    n_navigation: int = 90,
    n_information: int = 150,
    n_table: int = 40,
    seed: int = 42,
) -> list[dict]:
    """挖掘 navigation + information + table 三类 golden，返回行列表。

    每类按 _SOURCE_RATIO 分层。navigation 用各 doc 首 chunk；information/table 用
    随机抽的 text/table chunk。抽到但抽取失败（无合规句段）的样本跳过并补抽（best-effort）。
    """
    rng = random.Random(seed)
    rows: list[dict] = []
    seen_queries: set[str] = set()  # 全局去重，避免同 query 多行

    # 预取各源 indexable chunk（一次查询，内存分组）
    by_source: dict[str, list] = {}
    for src in _SOURCE_RATIO:
        by_source[src] = _indexable_by_source(session, src)
        logger.info("源 %s indexable chunk=%d", src, len(by_source[src]))

    # 每 doc 缓存 chunks.jsonl（seq->text），避免重复读 MinIO
    text_cache: dict[str, dict[int, str]] = {}

    def _text(doc_id, seq: int) -> str:  # type: ignore[no-untyped-def]
        key = str(doc_id)
        if key not in text_cache:
            # per-doc 兜底：MinIO 读失败不掀翻整个 mine()（与 _build_golden 逐 doc 降级一致，审视 B4）
            try:
                text_cache[key] = {r["seq"]: r.get("text", "") for r in storage.read_chunks(doc_id)}
            except Exception:  # noqa: BLE001 — 单 doc 读取失败缓存空 → 该 doc 的样本抽取失败被跳过补抽
                logger.warning("读 chunks.jsonl 失败 doc=%s，跳过", doc_id, exc_info=True)
                text_cache[key] = {}
        return text_cache[key].get(seq, "")

    def _emit(query: str | None, doc_id, chunk_id, source: str, qtype: str, idx: int) -> bool:
        if not query:
            return False
        q = query.strip()
        if q in seen_queries:
            return False
        seen_queries.add(q)
        cid = str(chunk_id) if chunk_id is not None else None
        rows.append(_make_row(f"{qtype[:3]}-{idx:04d}", q, str(doc_id), cid, source, qtype))
        return True

    # ── navigation：各源按配比选 doc，首选 content.md 顶部最长 H1 作标题，兜底首 chunk 行 ──
    nav_alloc = allocate_by_source(
        n_navigation, {s: len({r[1] for r in rows_}) for s, rows_ in by_source.items()}
    )
    nav_idx = 1
    for src, quota in nav_alloc.items():
        # doc -> 最小 seq 的 chunk（兜底用）
        first_chunk: dict = {}
        for chunk_id, doc_id, seq, _ctype in by_source[src]:
            key = str(doc_id)
            if key not in first_chunk or seq < first_chunk[key][1]:
                first_chunk[key] = (chunk_id, seq, doc_id)
        doc_keys = list(first_chunk.keys())
        rng.shuffle(doc_keys)
        got = 0
        for key in doc_keys:
            if got >= quota:
                break
            chunk_id, seq, doc_id = first_chunk[key]
            # 首选 content.md 真标题（distinctive），失败兜底首 chunk 行
            q = None
            try:
                q = extract_title_from_content_md(storage.read_content_md(doc_id))
            except Exception:  # noqa: BLE001 — content.md 读取失败则走兜底
                logger.warning(
                    "读 content.md 失败 doc=%s，navigation 走兜底", doc_id, exc_info=True
                )
            if not q:
                q = extract_navigation_query(_text(doc_id, seq))
            if _emit(q, doc_id, None, src, "navigation", nav_idx):
                nav_idx += 1
                got += 1

    # ── information：各源随机抽 text chunk 抽句 ──
    info_alloc = allocate_by_source(
        n_information,
        {s: sum(1 for r in rows_ if r[3] == "text") for s, rows_ in by_source.items()},
    )
    info_idx = 1
    for src, quota in info_alloc.items():
        text_chunks = [r for r in by_source[src] if r[3] == "text"]
        rng.shuffle(text_chunks)
        got = 0
        for chunk_id, doc_id, seq, _ctype in text_chunks:
            if got >= quota:
                break
            q = extract_information_query(_text(doc_id, seq))
            if _emit(q, doc_id, chunk_id, src, "information", info_idx):
                info_idx += 1
                got += 1

    # ── table：全源随机抽 table chunk（表格集中在 cninfo，不强分源）──
    all_tables: list = []
    for src, rows_ in by_source.items():
        all_tables.extend((src, r) for r in rows_ if r[3] == "table")
    rng.shuffle(all_tables)
    tbl_idx = 1
    for src, (chunk_id, doc_id, seq, _ctype) in all_tables:
        if tbl_idx > n_table:
            break
        q = extract_table_query(_text(doc_id, seq))
        if _emit(q, doc_id, chunk_id, src, "table", tbl_idx):
            tbl_idx += 1

    logger.info(
        "挖掘完成：navigation=%d information=%d table=%d 总=%d",
        sum(1 for r in rows if r["type"] == "navigation"),
        sum(1 for r in rows if r["type"] == "information"),
        sum(1 for r in rows if r["type"] == "table"),
        len(rows),
    )
    return rows


def write_golden(rows: list[dict], out: Path) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="抽取式 golden 主集挖掘（Tier 2 确定性核心）")
    parser.add_argument("--out", type=Path, default=_OUT_DEFAULT, help="输出 jsonl 路径")
    parser.add_argument("--n-navigation", type=int, default=90)
    parser.add_argument("--n-information", type=int, default=150)
    parser.add_argument("--n-table", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    from ingest.config import get_settings
    from ingest.db import get_sessionmaker
    from parse.storage import MinioParsedStorage

    settings = get_settings()
    session = get_sessionmaker()()
    storage = MinioParsedStorage(settings)
    try:
        rows = mine(
            session,
            storage,
            n_navigation=args.n_navigation,
            n_information=args.n_information,
            n_table=args.n_table,
            seed=args.seed,
        )
    finally:
        session.close()

    n = write_golden(rows, args.out)
    print(f"写入 {n} 行 → {args.out}")
    print("提示：这是抽取式挖掘的主集（非循环 gold）。人工抽查后跑 run_eval --golden 度量。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
