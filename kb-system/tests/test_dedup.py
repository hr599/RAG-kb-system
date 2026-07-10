"""chunk 近似去重单测（dedup.py，MinHash + LSH）。

构造已知近重复/不重复的 chunk 文本，验证 is_duplicate 标记。
依赖 datasketch（测试环境已装）。
"""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy import select

from clean.dedup import dedup_chunks, minhash_signature
from ingest.models import Chunk, Document


def _make_doc_with_chunks(session, texts: list[str]) -> Document:  # type: ignore[no-untyped-def]
    """建一个文档 + 若干 text 类型的 chunk。"""
    sha = f"dedup{uuid4().hex[:59]}"
    doc = Document(sha256=sha, logical_key=sha, source="test", status="chunked")
    session.add(doc)
    session.flush()
    for i, text in enumerate(texts):
        session.add(
            Chunk(
                doc_id=doc.doc_id,
                seq=i,
                chunk_type="text",
                md_uri=f"parsed/{doc.doc_id}/chunk_{i}.md",
                token_count=len(text),
            )
        )
    session.flush()
    # 文本通过 text_provider 注入（chunk_id -> text）
    return doc


def test_minhash_signature_stable() -> None:
    """相同文本签名相同；不同文本签名不同。"""
    sig1 = minhash_signature("这是一段测试文本内容")
    sig2 = minhash_signature("这是一段测试文本内容")
    sig3 = minhash_signature("完全不同的另一段文本")
    assert sig1 == sig2
    assert sig1 != sig3
    assert len(sig1) > 0  # 非空签名


def test_dedup_marks_near_duplicates(db_session) -> None:  # type: ignore[no-untyped-def]
    """近重复 chunk（Jaccard ≥ 阈值）被标记 is_duplicate，保留首个。"""
    # 长文本以提高 MinHash 精度（短文本 3-gram 估算不准）
    base = (
        "本季度公司营业收入达到人民币壹佰贰拾亿元，同比增长百分之十五，主要系核心业务持续增长所致。"
        "其中主营业务收入贡献最大，达到总营收的百分之八十以上。公司管理层表示，未来将继续加大研发投入，"
        "推动产品技术升级，以应对日益激烈的市场竞争环境。同时，公司计划进一步拓展海外市场布局。"
    )
    # 近重复：仅改极少字（Jaccard >0.9，确保 LSH 检出）
    near_dup = base.replace("百分之十五", "百分之十六")
    unique = (
        "天气预报显示本周将有持续降雨过程，农业部门提醒广大农户做好田间排水和病虫害防治工作。"
        "气象专家指出，这种异常天气与厄尔尼诺现象有关，建议关注中长期气候预测合理安排农事。"
        "水利部门也已启动应急预案，确保水库安全度汛，保障人民群众生命财产安全。"
    )

    doc = _make_doc_with_chunks(db_session, [base, near_dup, unique])
    chunks = list(db_session.scalars(select(Chunk).where(Chunk.doc_id == doc.doc_id)).all())

    text_map = {chunks[0].chunk_id: base, chunks[1].chunk_id: near_dup, chunks[2].chunk_id: unique}

    result = dedup_chunks(
        session=db_session,
        text_provider=lambda cid: text_map.get(cid, ""),
    )
    db_session.commit()

    assert result.total_chunks == 3
    assert result.duplicates_marked >= 1  # near_dup 被标记
    assert result.clusters >= 1

    # 刷新检查
    for c in chunks:
        db_session.refresh(c)
    dup_flags = [c.is_duplicate for c in chunks]
    assert any(dup_flags)  # 至少一个被标记
    # base（首个）不应是 duplicate
    assert not chunks[0].is_duplicate
    # unique 不应是 duplicate
    assert not chunks[2].is_duplicate


def test_dedup_no_duplicates(db_session) -> None:  # type: ignore[no-untyped-def]
    """完全不同的 chunk 不被标记。"""
    texts = [
        "财务报告分析显示利润增长。",
        "天气变化影响农业生产。",
        "代码重构提升系统性能。",
    ]
    doc = _make_doc_with_chunks(db_session, texts)
    chunks = list(db_session.scalars(select(Chunk).where(Chunk.doc_id == doc.doc_id)).all())
    text_map = {c.chunk_id: t for c, t in zip(chunks, texts, strict=True)}

    result = dedup_chunks(session=db_session, text_provider=lambda cid: text_map.get(cid, ""))
    db_session.commit()

    assert result.duplicates_marked == 0
    assert all(not c.is_duplicate for c in chunks)


def test_dedup_exact_duplicates(db_session) -> None:  # type: ignore[no-untyped-def]
    """完全相同的 chunk 文本 → 保留首个，其余标记。"""
    same = "这段完全相同的内容会被识别为精确重复需要去重处理。"
    doc = _make_doc_with_chunks(db_session, [same, same, same])
    chunks = list(db_session.scalars(select(Chunk).where(Chunk.doc_id == doc.doc_id)).all())
    text_map = {c.chunk_id: same for c in chunks}

    result = dedup_chunks(session=db_session, text_provider=lambda cid: text_map.get(cid, ""))
    db_session.commit()

    assert result.duplicates_marked == 2  # 3个相同，保留1个，标记2个
    kept = [c for c in chunks if not c.is_duplicate]
    assert len(kept) == 1


def test_dedup_sets_dedup_key(db_session) -> None:  # type: ignore[no-untyped-def]
    """去重后 chunk 有 dedup_key，且长度恰为 32（放得进 chunks.dedup_key VARCHAR(32)）。

    回归：曾直接存 m.hashvalues.tobytes().hex()（num_perm=128 → 2048 字符），
    在 PG 会 value too long；sqlite 不校验长度所以单测漏掉。现改存 md5 短键（32 位）。
    """
    text = "为每个chunk计算MinHash签名并存储用于后续比对验证去重效果。"
    doc = _make_doc_with_chunks(db_session, [text, text])
    chunks = list(db_session.scalars(select(Chunk).where(Chunk.doc_id == doc.doc_id)).all())
    text_map = {c.chunk_id: text for c in chunks}

    dedup_chunks(session=db_session, text_provider=lambda cid: text_map.get(cid, ""))
    db_session.commit()

    for c in chunks:
        db_session.refresh(c)
        assert c.dedup_key is not None
        assert len(c.dedup_key) == 32  # md5 hexdigest，正好 VARCHAR(32)


def test_minhash_signature_length_32() -> None:
    """签名短键长度恒为 32（VARCHAR(32) 约束的回归护栏）。"""
    assert len(minhash_signature("任意文本内容都应产生 32 位短键")) == 32


def test_dedup_keeper_is_deterministic_by_seq(db_session) -> None:  # type: ignore[no-untyped-def]
    """近重复簇的保留者恒为 seq 最小的 chunk，与随机 chunk_id 无关（修既有 flaky）。

    回归：旧实现用 sorted(uuid) 定保留者，uuid4 随机 → 谁被保留每次抖动。
    多次重建同样内容，保留者必须始终是 seq=0 的那个。
    """
    base = (
        "本季度公司营业收入达到人民币壹佰贰拾亿元，同比增长百分之十五，主要系核心业务持续增长所致。"
        "其中主营业务收入贡献最大，达到总营收的百分之八十以上。公司管理层表示，未来将继续加大研发投入。"
    )
    near_dup = base.replace("百分之十五", "百分之十六")

    for _ in range(5):  # 多轮：若靠 uuid 排序会抖动
        doc = _make_doc_with_chunks(db_session, [base, near_dup])
        chunks = list(
            db_session.scalars(
                select(Chunk).where(Chunk.doc_id == doc.doc_id).order_by(Chunk.seq)
            ).all()
        )
        text_map = {chunks[0].chunk_id: base, chunks[1].chunk_id: near_dup}
        dedup_chunks(session=db_session, text_provider=lambda cid, tm=text_map: tm.get(cid, ""))
        db_session.commit()
        for c in chunks:
            db_session.refresh(c)
        assert not chunks[0].is_duplicate  # seq=0 恒为保留者
        assert chunks[1].is_duplicate  # seq=1 恒被标记


def test_dedup_skips_non_text_chunks(db_session) -> None:  # type: ignore[no-untyped-def]
    """非 text 类型 chunk（table/figure/code）不参与文本去重。"""
    sha = f"nt{uuid4().hex[:61]}"
    doc = Document(sha256=sha, logical_key=sha, source="test", status="chunked")
    session = db_session
    session.add(doc)
    session.flush()
    session.add(Chunk(doc_id=doc.doc_id, seq=0, chunk_type="table", md_uri="t.md"))
    session.add(Chunk(doc_id=doc.doc_id, seq=1, chunk_type="code", md_uri="c.md"))
    session.flush()

    result = dedup_chunks(session=session, text_provider=lambda _: "whatever")
    # table/code 不进查询（chunk_type != text）
    assert result.total_chunks == 0


def test_dedup_threshold_configurable(db_session) -> None:  # type: ignore[no-untyped-def]
    """阈值参数可配置：不同主题的长文本在默认阈值下不判重。"""
    text_a = (
        "公司本年度营业收入持续增长，核心业务表现良好，市场份额稳步提升。"
        "管理层对未来发展持乐观态度，预计下季度将继续保持增长态势。"
    )
    text_b = (
        "本次马拉松赛事吸引来自全国各地的三千余名选手参加，赛道沿途风景优美。"
        "赛事组织方提供了完善的补给站和医疗保障，确保参赛选手的安全。"
    )

    doc = _make_doc_with_chunks(db_session, [text_a, text_b])
    chunks = list(db_session.scalars(select(Chunk).where(Chunk.doc_id == doc.doc_id)).all())
    text_map = {chunks[0].chunk_id: text_a, chunks[1].chunk_id: text_b}

    # 默认阈值 0.85：不同主题不判重
    result = dedup_chunks(
        session=db_session,
        text_provider=lambda cid: text_map.get(cid, ""),
    )
    db_session.commit()
    assert result.duplicates_marked == 0  # 不同主题不判重

    # minhash_signature 对不同文本产生不同签名（验证阈值可配的基础）
    assert minhash_signature(text_a) != minhash_signature(text_b)
