"""_mine_golden_llm 纯函数 + 编排（注入 fake gen）单测，不连栈。"""

from __future__ import annotations

from eval._mine_golden_llm import (
    build_paraphrase_messages,
    build_refusal_messages,
    generate_refusal_rows,
    generate_semantic_rows,
    is_low_overlap,
    lexical_overlap,
    parse_numbered_list,
)


class _FakeGen:
    """按预设脚本返回的 gen 替身（generate 依次吐 responses）。"""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[list] = []

    def generate(self, messages):  # type: ignore[no-untyped-def]
        self.calls.append(messages)
        return self._responses.pop(0) if self._responses else ""


def test_lexical_overlap_identical_and_disjoint() -> None:
    assert lexical_overlap("本公司营业收入增长", "本公司营业收入增长") == 1.0
    assert lexical_overlap("abcd", "wxyz") == 0.0


def test_is_low_overlap_rejects_echo_and_short() -> None:
    original = "本公司报告期内实现营业收入大幅增长主要来自海外市场"
    assert not is_low_overlap(original, original)  # 照抄 → 高重合，拒
    assert not is_low_overlap(original, "太短")  # 长度不足，拒
    # 换词改写（低重合）→ 收
    assert is_low_overlap(original, "这家企业去年海外销售额为何显著提升")


def test_parse_numbered_list_variants() -> None:
    text = '1. 第一个查询\n2、第二个查询\n- 第三个\n"第四个带引号"\n\n3) 第五个'
    items = parse_numbered_list(text)
    assert items == ["第一个查询", "第二个查询", "第三个", "第四个带引号", "第五个"]


def test_build_messages_roles() -> None:
    m = build_paraphrase_messages("某陈述句")
    assert [x.role for x in m] == ["system", "user"]
    assert m[1].content == "某陈述句"
    r = build_refusal_messages(15)
    assert r[0].role == "system" and "15" in r[0].content


def test_generate_semantic_inherits_gold_and_guards_overlap() -> None:
    source = [
        {
            "qid": "inf-0001",
            "query": "本公司报告期内实现营业收入大幅增长主要来自海外市场拓展",
            "gold_doc_ids": ["dA"],
            "gold_chunk_ids": ["cA"],
            "source": "cninfo",
            "type": "information",
        },
    ]
    # 第一次改写照抄（高重合，拒）→ 重试第二次低重合（收）
    gen = _FakeGen(
        [
            "本公司报告期内实现营业收入大幅增长主要来自海外市场拓展",  # echo
            "这家企业去年的海外业务为何带来显著销售提升",  # 低重合改写
        ]
    )
    rows = generate_semantic_rows(gen, source, n=1, max_attempts=2)
    assert len(rows) == 1
    r = rows[0]
    assert r["type"] == "semantic"
    assert r["gold_doc_ids"] == ["dA"]  # gold 继承（非循环）
    assert r["gold_chunk_ids"] == ["cA"]
    assert r["origin_qid"] == "inf-0001"
    assert r["query"] == "这家企业去年的海外业务为何带来显著销售提升"
    assert len(gen.calls) == 2  # 重试了一次


def test_generate_semantic_skips_when_all_attempts_high_overlap() -> None:
    source = [
        {
            "qid": "inf-0001",
            "query": "本公司报告期内实现营业收入大幅增长主要来自海外市场拓展",
            "gold_doc_ids": ["dA"],
            "gold_chunk_ids": ["cA"],
            "type": "information",
        },
    ]
    original = source[0]["query"]
    gen = _FakeGen([original, original])  # 两次都照抄 → 高重合 → 跳过
    rows = generate_semantic_rows(gen, source, n=1, max_attempts=2)
    assert rows == []
    assert len(gen.calls) == 2  # 两次都试了


def test_generate_semantic_only_uses_information_rows() -> None:
    source = [
        {"qid": "nav-1", "query": "某公司", "type": "navigation", "gold_doc_ids": ["d"]},
        {"qid": "tab-1", "query": "123 456", "type": "table", "gold_doc_ids": ["d"]},
    ]
    gen = _FakeGen(["完全不同的一个改写问题内容"])
    rows = generate_semantic_rows(gen, source, n=5)
    assert rows == []  # 无 information 源行 → 不生成，也不调 gen
    assert gen.calls == []


def test_generate_refusal_rows_schema_and_dedup() -> None:
    # 重复项 A 出现在填满 n 之前：有去重→[A,B]（互异）；无去重→[A,A]。
    # （若把重复放末尾，n-cap 的 break 会先于去重触发，测不出 dedup——见审视 §5.30 🟡1）
    gen = _FakeGen(
        ["1. 虚构公司ABC去年净利润是多少\n2. 虚构公司ABC去年净利润是多少\n3. 错误码ERR-99999含义"]
    )
    rows = generate_refusal_rows(gen, n=2, batch=10)
    assert len(rows) == 2
    assert rows[0]["query"] != rows[1]["query"]  # 真去重（撤销 dedup 会变 [A,A] → 红）
    for r in rows:
        assert r["type"] == "refusal-trap"
        assert r["gold_doc_ids"] == [] and r["gold_chunk_ids"] == []
        assert r["expected_denied"] is True
        assert r["needs_review"] is True
