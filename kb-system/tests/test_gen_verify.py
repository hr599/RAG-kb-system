"""gen/verify 引用后校验单测（Phase 2a）。"""

from __future__ import annotations

from gen.verify import (
    FakeNliJudge,
    char_containment,
    char_overlap,
    verify_answer,
)
from retrieval.types import RetrievedChunk


def _hit(chunk_id: str, score: float, text: str, parent_text: str = "") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=f"doc_{chunk_id}",
        score=score,
        chunk_type="text",
        text=text,
        parent_text=parent_text,
    )


# ── char_overlap 纯函数 ──


def test_char_overlap_identical() -> None:
    assert char_overlap("研发费用为100万", "研发费用为100万") == 1.0


def test_char_overlap_disjoint() -> None:
    assert char_overlap("完全不同的内容", "毫无关联的文字") == 0.0


def test_char_overlap_partial() -> None:
    score = char_overlap("研发费用增长", "研发费用下降")
    assert 0.0 < score < 1.0


def test_char_overlap_empty() -> None:
    assert char_overlap("", "内容") == 0.0
    assert char_overlap("内容", "") == 0.0


# ── char_containment 纯函数（审视 R2：parent 长文本不稀释）──


def test_char_containment_fully_contained() -> None:
    """claim 完全被 source 包含 → 1.0（不受 source 长度影响）。"""
    source = "本报告期公司实现营业收入总额达五十亿元整。" * 50  # 长 source
    claim = "公司实现营业收入总额达五十亿元整"
    assert char_containment(claim, source) == 1.0


def test_char_containment_partial() -> None:
    """claim 部分被包含 → 0 < x < 1。"""
    assert 0.0 < char_containment("研发费用增长", "研发费用下降") < 1.0


def test_char_containment_disjoint() -> None:
    """无交集 → 0.0。"""
    assert char_containment("完全不同的内容", "毫无关联的文字") == 0.0


def test_char_containment_empty() -> None:
    """空 claim 或空 source → 0.0（无除零）。"""
    assert char_containment("", "内容") == 0.0
    assert char_containment("内容", "") == 0.0


def test_char_containment_not_symmetric() -> None:
    """containment 非对称（审视 R2：与 Jaccard 的关键区别）。

    短 claim 在长 source 中 → containment 高；反过来长 source 在短 claim 中 → 低。
    这正是 parent 场景所需：claim 被 parent 支持 ≠ parent 被 claim 支持。
    """
    source = "公司实现营业收入达五十亿元整相比去年增长百分之三十" * 10
    claim = "公司实现营业收入达五十亿元整"
    assert char_containment(claim, source) > char_containment(source, claim)


# ── verify_answer 集成 ──


def test_verify_high_overlap_passes() -> None:
    """引用句与 chunk 高重叠 → 通过（overlap_pass）。"""
    hits = [_hit("c1", 0.9, "公司研发费用为100万元")]
    answer = "公司研发费用为100万元[1]。"
    r = verify_answer(answer, hits)
    assert len(r.claims) == 1
    assert r.claims[0].passed
    assert r.claims[0].reason == "overlap_pass"
    assert r.n_degraded == 0
    # 答案未被改写
    assert "无法确认" not in r.answer


def test_verify_low_overlap_degraded_without_nli() -> None:
    """引用句与 chunk 低重叠、无 NLI → 降级。"""
    hits = [_hit("c1", 0.9, "天气晴朗")]
    answer = "公司利润大幅增长[1]。"
    r = verify_answer(answer, hits, nli_judge=None)
    assert r.n_degraded == 1
    assert r.claims[0].passed is False
    assert r.claims[0].reason == "degraded"
    assert "无法确认" in r.answer


def test_verify_nli_rescues_low_overlap() -> None:
    """低重叠但 NLI 判 entail → 撤销降级（nli_pass）。

    审视 M2：旧测试断言包在 `if overlap<0.99:` 守护里，前提一变即零断言通过（假绿）。
    改用可控 judge + 去 if 守护：先固定前提（assert overlap < threshold），再断言结论。
    """
    hits = [_hit("c1", 0.9, "研发投入达100万")]
    answer = "研发投入达100万左右[1]。"  # 与 chunk 接近但 ngram 因"左右"略降
    r = verify_answer(answer, hits, nli_judge=FakeNliJudge(), overlap_threshold=0.99)
    # 固定前提：重叠确实不达标（否则 NLI 不会触发，测试无意义）
    assert r.claims[0].overlap_score < 0.99
    # NLI 救回 → nli_pass
    assert r.claims[0].passed
    assert r.claims[0].reason == "nli_pass"
    assert r.n_degraded == 0


class _ControllableNliJudge:
    """可控 NLI 替身（审视 M2）：构造时决定 entail 结果，测真 NLI 契约两条路径。

    旧 FakeNliJudge 本质是重复的一级重叠算法（非 entailment 判定），无法验证
    "一级 fail + 二级 entail/no-entail" 的分支逻辑。
    """

    def __init__(self, entail_result: bool) -> None:
        self._result = entail_result

    def entailed(self, sentence: str, chunk_text: str) -> bool:
        return self._result


def test_nli_rescues_when_entail() -> None:
    """一级重叠 fail + 二级 NLI entail → nli_pass（审视 M2 真契约）。"""
    hits = [_hit("c1", 0.9, "天气晴朗无云")]
    answer = "今天晴空万里[1]。"  # 与 chunk 低重叠
    judge = _ControllableNliJudge(entail_result=True)
    r = verify_answer(answer, hits, nli_judge=judge, overlap_threshold=0.99)
    assert r.claims[0].overlap_score < 0.99  # 一级确实 fail
    assert r.claims[0].passed
    assert r.claims[0].reason == "nli_pass"
    assert r.n_degraded == 0


def test_nli_confirms_degradation_when_no_entail() -> None:
    """一级重叠 fail + 二级 NLI not entail → degraded（审视 M2 真契约）。"""
    hits = [_hit("c1", 0.9, "天气晴朗无云")]
    answer = "公司利润大幅增长[1]。"  # 与 chunk 完全无关
    judge = _ControllableNliJudge(entail_result=False)
    r = verify_answer(answer, hits, nli_judge=judge, overlap_threshold=0.99)
    assert r.claims[0].overlap_score < 0.99
    assert not r.claims[0].passed
    assert r.claims[0].reason == "degraded"
    assert r.n_degraded == 1


def test_verify_multi_ref_takes_best_overlap() -> None:
    """多引用 [1][2] 取最高重叠：ref2 高重叠即通过。"""
    hits = [_hit("c1", 0.8, "无关内容"), _hit("c2", 0.9, "营收增长20%")]
    answer = "营收增长20%[1][2]。"
    r = verify_answer(answer, hits)
    assert r.claims[0].passed  # ref2 的高重叠救回
    assert r.n_degraded == 0


def test_verify_multi_ref_best_not_first() -> None:
    """多引用取"最高重叠"而非"首个 ref"——隔离 best-vs-first（审视 I1）。

    盲区：旧 test_verify_multi_ref_takes_best_overlap 里 ref1（高分 chunk）恰好高重叠，
    改实现为"只查首个 ref"仍 passed，测试抓不到。本用例让首个 ref（id1=高分 chunk）
    低重叠、第二个 ref（id2=低分 chunk）高重叠——只有"取最高"才 passed、"取首个"降级。

    order_hits 按 score 降序：c_high(0.9)→id1（低重叠文本）、c_low(0.5)→id2（高重叠文本）。
    """
    hits = [_hit("c_high", 0.9, "完全无关的天气内容"), _hit("c_low", 0.5, "营收增长20%")]
    answer = "营收增长20%[1][2]。"
    r = verify_answer(answer, hits)
    assert r.claims[0].passed, (
        "取最高重叠（ref2=c_low 高重叠）应通过；取首个（ref1=c_high 低重叠）会降级"
    )
    assert r.n_degraded == 0


def test_verify_no_citation_sentences_skipped() -> None:
    """无编号的句子不校验（不抽取）。"""
    hits = [_hit("c1", 0.9, "内容")]
    answer = "这是一段没有引用的话。"
    r = verify_answer(answer, hits)
    assert r.claims == []
    assert r.n_degraded == 0


def test_verify_dedup_refs() -> None:
    """重复编号 [1][1] 去重为 [1]。"""
    hits = [_hit("c1", 0.9, "研发费用为100万")]
    answer = "研发费用为100万[1][1]。"
    r = verify_answer(answer, hits)
    assert r.claims[0].refs == [1]


def test_verify_threshold_configurable() -> None:
    """阈值可配：高阈值让原本通过的句降级。"""
    hits = [_hit("c1", 0.9, "研发费用增长10%")]
    answer = "研发费用增长10%[1]。"
    # 默认阈值通过
    r1 = verify_answer(answer, hits)
    assert r1.claims[0].passed
    # 极高阈值（0.99）+ 无 NLI → 降级
    r2 = verify_answer(answer, hits, overlap_threshold=0.99)
    assert r2.claims[0].passed is False


def test_verify_answer_preserves_non_degraded_sentences() -> None:
    """多句答案中只有未通过的句被替换，通过句保留。"""
    hits = [_hit("c1", 0.9, "营收100万"), _hit("c2", 0.8, "无关")]
    answer = "营收100万[1]。利润大幅增长[2]。"
    r = verify_answer(answer, hits)
    assert "营收100万[1]" in r.answer  # 通过句保留
    assert "无法确认" in r.answer  # ref2 降级
    assert r.n_degraded == 1


# ── 审视 S4：逗号/连字符编号 ──


def test_verify_handles_comma_refs() -> None:
    """[1,2] 逗号编号应被解析（不漏校验）。"""
    hits = [_hit("c1", 0.9, "研发费用为100万"), _hit("c2", 0.8, "研发费用为100万")]
    answer = "研发费用为100万[1,2]。"
    r = verify_answer(answer, hits)
    assert len(r.claims) == 1
    assert r.claims[0].refs == [1, 2]
    assert r.claims[0].passed
    assert r.n_degraded == 0


def test_verify_handles_comma_with_space_refs() -> None:
    """[1, 2] 带空格逗号编号也应解析（带空格的逗号）。"""
    hits = [_hit("c1", 0.9, "研发费用为100万"), _hit("c2", 0.8, "研发费用为100万")]
    answer = "研发费用为100万[1, 2]。"
    r = verify_answer(answer, hits)
    assert r.claims[0].refs == [1, 2]
    assert r.claims[0].passed


def test_verify_handles_dash_range_refs() -> None:
    """[1-3] 连字符区间编号应展开为 [1,2,3]（审视 S4）。"""
    hits = [
        _hit("c1", 0.9, "研发费用为100万"),
        _hit("c2", 0.8, "研发费用为100万"),
        _hit("c3", 0.7, "研发费用为100万"),
    ]
    answer = "研发费用为100万[1-3]。"
    r = verify_answer(answer, hits)
    assert r.claims[0].refs == [1, 2, 3]
    assert r.claims[0].passed


def test_verify_out_of_range_ref_warns(caplog) -> None:
    """引用越界编号（[5] 但只 1 个 hit）→ warning 告警 + ref 从 refs 剔除（审视 S4/F8/M2/Y5）。"""
    import logging

    hits = [_hit("c1", 0.9, "天气晴朗")]
    answer = "公司利润大幅增长[5]。"
    with caplog.at_level(logging.WARNING, logger="gen.verify"):
        r = verify_answer(answer, hits)
    assert r.n_degraded == 1
    # warning 存在（按 logger 名 + level 匹配，不绑文案——Y5 脆性修复）
    assert any(
        rec.name == "gen.verify" and rec.levelno == logging.WARNING for rec in caplog.records
    )
    # 越界 ref 被剔除（M2：不透传脏数据）
    assert 5 not in r.claims[0].refs


# ── 审视 S5：parent 来源引用不误降级 ──


def test_verify_parent_sourced_claim_passes() -> None:
    """答案引用 parent_text 中的事实 → 不应误降级（prompt 给 LLM 看 parent，verify 也要认）。

    parent_text='2023年子公司A营业收入达5亿元同比增长30%'，child text='子公司A'。
    模型正确从 parent 提取事实并标 [1]，verify 只比对 child 必然低重叠→误降级（bug）。
    修复后 parent+child 联合校验，应通过。
    """
    hits = [_hit("c1", 0.9, "子公司A", parent_text="2023年子公司A营业收入达5亿元同比增长30%")]
    answer = "2023年子公司A营业收入达5亿元同比增长30%[1]。"
    r = verify_answer(answer, hits)
    assert r.claims[0].passed  # parent 来源应通过
    assert r.n_degraded == 0


# ── 审视 S7：降级 span 替换不子串污染 ──


def test_verify_degradation_no_substring_pollution() -> None:
    """降级句文本是另一句子串时，span 偏移替换不应误伤（审视 S7/Y1）。

    关键：claim1 的文本 '利润大增[1]' 是 claim2 '公司利润大增[1]持续[2]' 的子串。
    旧 str.replace（对含编号的 sentence 做全局替换）会把第二句里的子串也替换，
    产出病句 '公司根据检索结果无法确认[1]持续[2]'。span 偏移替换按位置精确替换，
    只改第一句的区间，第二句独立降级。

    Y1 复审：旧测试用 seg_full（含句号）构造，claim1 恰好不是 claim2 子串，
    旧 replace 也不污染——测试无法区分修复是否生效（删 span 仍过）。本用例
    用真子串关系，删 span 改回 replace 会红。
    """
    hits = [_hit("c1", 0.9, "天气晴朗"), _hit("c2", 0.8, "微风")]
    # 两句都低重叠，且 claim1 '利润大增[1]' 是 claim2 的子串
    answer = "利润大增[1]。公司利润大增[1]持续[2]。"
    r = verify_answer(answer, hits)
    assert r.n_degraded == 2
    # 两个降级标记
    assert r.answer.count("无法确认") == 2
    # 核心断言：第二句不应被子串污染成病句
    # （旧 str.replace 把第二句里的"利润大增[1]"子串也替换的产物：
    #  '公司根据检索结果无法确认[1]持续[2]'）
    assert "公司根据检索结果无法确认[1]持续" not in r.answer


# ── 第二轮审视 R1：转义域不一致——LLM 回显实体不应误降级 ──


def test_verify_html_entities_in_answer_not_misgraded() -> None:
    """LLM 回显 XML 实体（&gt; &lt;）时不应误降级（审视 R1）。

    prompt 给 LLM 转义后的文本（chunk `5 > 3` → prompt 里 `5 &gt; 3`）。
    GLM 系列在代码/符号场景常原样回显实体。verify 比对前应对 answer 做
    html.unescape 统一到原始语义域，否则 overlap 骤降误降级。
    """
    hits = [_hit("c1", 0.9, "5 > 3 and 2 < 4")]
    # LLM 原样回显实体
    answer = "5 &gt; 3 and 2 &lt; 4[1]。"
    r = verify_answer(answer, hits)
    assert r.n_degraded == 0, f"应通过但降级了：overlap={r.claims[0].overlap_score}"
    assert r.claims[0].passed


def test_verify_amp_entity_in_answer() -> None:
    """LLM 回显 &amp; 实体时也不误降级（R1 补充：& 也被 _escape 转义）。"""
    hits = [_hit("c1", 0.9, "A & B 公司")]
    answer = "A &amp; B 公司[1]。"
    r = verify_answer(answer, hits)
    assert r.n_degraded == 0


# ── 第二轮审视 R2：parent 纳入不应稀释长 parent 的重叠 ──


def test_verify_long_parent_claim_not_diluted() -> None:
    """长 parent（真实量级 ~2000+ 字）下逐字引用 parent 事实不应被稀释误降级（R2）。

    R2 回归：parent_text 拼进 chunk_texts 后，3-gram Jaccard 并集随 parent 膨胀，
    短 claim 重叠被稀释。分桶修复（先比 child 不够再单独比 parent）取最高重叠，
    避免 parent 长度惩罚。
    """
    long_parent = (
        "本报告期公司实现营业收入总额达五十亿元整，相比去年同期增长了百分之三十。其中主营业务收入贡献最大。"
        * 50
    )
    claim = "公司实现营业收入总额达五十亿元整[1]。"
    hits = [_hit("c1", 0.9, "子公司A", parent_text=long_parent)]
    r = verify_answer(claim, hits)
    assert r.n_degraded == 0, f"长 parent 下逐字引用不应降级：overlap={r.claims[0].overlap_score}"
    assert r.claims[0].passed


def test_verify_child_still_compared_when_parent_empty() -> None:
    """parent 为空时正常比 child（分桶修复不应破坏既有行为）。"""
    hits = [_hit("c1", 0.9, "研发费用为100万", parent_text="")]
    answer = "研发费用为100万[1]。"
    r = verify_answer(answer, hits)
    assert r.claims[0].passed
    assert r.n_degraded == 0


# ── 第二轮审视 Y2：parent 改写场景（真实 LLM 行为）──


def test_verify_parent_paraphrased_claim() -> None:
    """从 parent 改写引用（非逐字）也应能在高重叠下通过（Y2，第四轮加固断言）。

    逐字搬测试假绿（必高重叠），真实 LLM 会改写。分桶后 parent 单独比，
    改写句的重叠不被 child 稀释。第四轮审视：旧测试只断言 overlap>0.2 不断言 passed，
    是假绿（0.7 阈值引入的误拒测不到）。加固为断言 passed。
    """
    parent = "2023年子公司A营业收入达5亿元同比增长30%"
    hits = [_hit("c1", 0.9, "子公司A", parent_text=parent)]
    # 改写：省略"2023年"、调整语序，核心事实词高度重叠（containment ~0.82）
    answer = "子公司A营业收入达5亿元同比增长三成[1]。"
    r = verify_answer(answer, hits)
    assert r.claims[0].passed  # 高重叠改写应通过（加固：锁定 passed 而非弱断言）
    assert r.n_degraded == 0


def test_verify_parent_heavy_paraphrase_known_limitation() -> None:
    """已知局限：大幅改写（containment <0.7）会被误拒——待 NLI 二级修复（A2 锁定）。

    Phase 2a 字面重叠的固有限限：大幅改写（省略多词/换表述）containment 落在 0.3-0.6，
    被 0.7 阈值拒绝。这是"误拒"（false negative，安全侧偏保守），比"放行幻觉"安全，
    可接受。根本解是 NLI 二级校验（待接 chat-cheap）。本测试锁定当前行为，防未来
    误改阈值时丢失这个已知 trade-off 的记录。
    """
    parent = "本报告期公司实现营业收入总额达五十亿元整，相比去年同期增长了百分之三十。"
    hits = [_hit("c1", 0.9, "子公司A", parent_text=parent)]
    # 大幅改写：保留核心词但省略多字，containment ~0.5
    answer = "营业收入约五十亿[1]。"
    r = verify_answer(answer, hits)
    # 已知行为：大幅改写被误拒（保守侧）
    assert not r.claims[0].passed  # 锁定当前保守行为
    assert 0.3 < r.claims[0].overlap_score < 0.7  # 落在阈值与底线之间


def test_verify_single_char_antonym_known_limitation() -> None:
    """已知局限：单字反义篡改（"最大"→"最小"）containment 高，0.7 挡不住（A2 锁定）。

    字面重叠对单字反义天生无力（改一个字 containment 仍 ~0.82）。根本防御靠 NLI。
    本测试锁定当前"放行"行为，标注为已知局限，待 NLI 二级校验修复后此测试应改红。
    """
    parent = "本报告期公司实现营业收入总额达五十亿元整，其中主营业务收入贡献最大。"
    hits = [_hit("c1", 0.9, "子公司A", parent_text=parent)]
    answer = "主营业务收入贡献最小[1]。"  # 单字反义篡改
    r = verify_answer(answer, hits)
    # 已知局限：当前放行（containment ~0.82 > 0.7），待 NLI 修复
    assert r.claims[0].passed  # 锁定当前"放行"行为
    assert r.claims[0].overlap_score > 0.7  # 确认是高 containment 导致放行


# ── 第二轮审视 M2：越界 ref 从 ClaimCheck.refs 剔除 ──


def test_verify_out_of_range_ref_removed_from_claim_refs() -> None:
    """越界 ref 不应透传到 ClaimCheck.refs（审视 M2）。

    LLM 幻觉 [25]（只 1 个 hit），verify 内部 warning + 跳过比对，
    但 ClaimCheck.refs 应剔除越界编号（只保留有 chunk 的），避免透传到
    CitationOut.refs 导致审计回溯 IndexError。
    """
    hits = [_hit("c1", 0.9, "天气晴朗")]
    answer = "公司利润大幅增长[1][25]。"
    r = verify_answer(answer, hits)
    assert r.n_degraded == 1
    # refs 应只含合法编号 1，不含越界 25
    assert 25 not in r.claims[0].refs
    assert 1 in r.claims[0].refs


# ── 第三轮审视 A2：containment 独立阈值——篡改 claim 应被拒 ──


def test_verify_parent_tampered_claim_rejected() -> None:
    """parent containment 0.7 阈值应挡住低重叠篡改 claim（审视 A2）。

    R2 用 containment 解决稀释，但 containment 对篡改（反向/改数）也给高分。
    parent_threshold=0.7 挡住大部分篡改（overlap 0.33-0.6），忠实逐字引用（1.0）不受影响。
    """
    parent = "本报告期公司实现营业收入总额达五十亿元整，相比去年同期增长了百分之三十。其中主营业务收入贡献最大。"
    hits = [_hit("c1", 0.9, "子公司A", parent_text=parent)]
    # 篡改：五十亿→四十亿（containment ~0.6，应被 0.7 阈值拒绝）
    r = verify_answer("营业收入总额达四十亿元整[1]。", hits)
    assert r.n_degraded == 1, f"篡改 claim 应被拒绝：overlap={r.claims[0].overlap_score}"
    assert not r.claims[0].passed


def test_verify_parent_faithful_claim_still_passes() -> None:
    """忠实逐字引用 parent 仍通过（A2 阈值提升不应误伤忠实引用）。"""
    parent = "本报告期公司实现营业收入总额达五十亿元整，相比去年同期增长了百分之三十。"
    hits = [_hit("c1", 0.9, "子公司A", parent_text=parent)]
    r = verify_answer("营业收入总额达五十亿元整[1]。", hits)
    assert r.n_degraded == 0
    assert r.claims[0].passed


def test_verify_parent_threshold_configurable() -> None:
    """parent_threshold 可配：低阈值放行篡改，高阈值拒绝（验证分桶独立性）。"""
    parent = "本报告期公司实现营业收入总额达五十亿元整，相比去年同期增长了百分之三十。"
    hits = [_hit("c1", 0.9, "子公司A", parent_text=parent)]
    # 篡改 claim，containment ~0.6
    answer = "营业收入下降百分之三十[1]。"
    # 默认 0.7 → 拒绝
    r1 = verify_answer(answer, hits)
    assert not r1.claims[0].passed
    # 放宽到 0.3 → 放行（证明阈值生效）
    r2 = verify_answer(answer, hits, parent_threshold=0.3)
    assert r2.claims[0].passed


# ── 第三轮审视 B3：实体编码编号不应绕过抽取 ──


def test_verify_entity_encoded_citation_not_bypassed() -> None:
    """LLM 用 &#91;1&#93; 代替 [1] 时不应绕过校验（审视 B3）。

    B3 修复前：unescape 在抽取之后，_CITATION_RE 只认字面 [n]，实体编号不被抽取
    → 幻觉句跳过校验。修复后：入口 unescape 使实体编号还原再抽取。
    """
    hits = [_hit("c1", 0.9, "天气晴朗")]
    # &#91; = [，&#93; = ]，&#91;1&#93; = [1]
    answer = "公司利润大幅增长&#91;1&#93;。"
    r = verify_answer(answer, hits)
    # 应被抽取并降级（与 chunk 无关的幻觉句）
    assert len(r.claims) == 1, "实体编码编号应被还原后抽取"
    assert r.n_degraded == 1
    assert not r.claims[0].passed


# ── 第三轮审视 B2：chunk 含字面实体时对称 unescape ──


def test_verify_chunk_with_literal_entity_symmetric() -> None:
    """chunk 含字面 &amp; 时，answer 逐字引用不应误降级（审视 B2）。

    B2 修复前：只对 answer unescape 不对 chunk unescape，域不一致。
    修复后：两侧对称 unescape，逐字引用 overlap 高。
    """
    hits = [_hit("c1", 0.9, "使用 A &amp; B 标签")]
    r = verify_answer("使用 A &amp; B 标签[1]。", hits)
    assert r.n_degraded == 0, f"字面实体逐字引用不应降级：overlap={r.claims[0].overlap_score}"
    assert r.claims[0].passed


# ── 审视 rev1：句点不误切金融小数（review 子 agent 发现的 blocking）──


def test_verify_decimal_in_claim_not_truncated() -> None:
    """金融文本中的小数不应被句点分句截断（审视 rev1）。

    旧 _SENTENCE_SPLIT 含英文句点 '.'，把 '营收100.5万[1]。' 切成 '营收100' + '.5万[1]。',
    后半段 '5万[1]。' 与 chunk 重叠骤降 → 忠实引用被误降级。修复：分句只用中文句末标点。
    """
    hits = [_hit("c1", 0.9, "公司研发费用为100.5万元")]
    answer = "公司研发费用为100.5万元[1]。"
    r = verify_answer(answer, hits)
    assert r.n_degraded == 0, f"含小数的忠实引用不应降级：overlap={r.claims[0].overlap_score}"
    assert r.claims[0].passed


def test_verify_percentage_in_claim_not_truncated() -> None:
    """百分比/版本号等含句点的内容同样不应误切（审视 rev1）。"""
    hits = [_hit("c1", 0.9, "利润增长达12.5%")]
    answer = "利润增长达12.5%[1]。"
    r = verify_answer(answer, hits)
    assert r.n_degraded == 0
    assert r.claims[0].passed


# ── 审视 rev2：英文多句合并的已知局限锁定 ──


def test_verify_english_multi_sentence_known_limitation() -> None:
    """已知局限：纯英文多句（英文句号分隔）被合并成单个 claim（审视 rev2）。

    分句正则去掉英文句点后（rev1 修小数 bug），"Revenue grew[1]. Foo bar[2]."
    无中文句末标点 → 整段作一个 claim，refs=[1,2] 合并。削弱逐句校验精度，
    但本系统 SYSTEM_PROMPT 为中文，非目标场景。本测试锁定当前行为——
    未来引入英文场景支持时此测试应改红（届时需更精细分句器）。
    """
    hits = [_hit("c1", 0.9, "Revenue grew"), _hit("c2", 0.8, "天气晴朗")]
    answer = "Revenue grew[1]. Foo bar[2]."
    r = verify_answer(answer, hits)
    # 锁定：合并成单 claim（而非两句独立 claim）
    assert len(r.claims) == 1, "当前行为：英文多句合并为单 claim"
    assert r.claims[0].refs == [1, 2]
    # 锁定核心危害（审视 rev3）：第二句 "Foo bar[2]" 与 chunk[2] "天气晴朗" 完全无关，
    # 本应降级；但合并成单 claim 后，第一句 "Revenue grew" 的高 overlap 掩盖了第二句的低重叠，
    # 整句判 passed → n_degraded==0（假通过）。这才是"逐句校验精度被削弱"的真实后果，
    # 未来引入英文分句支持后 n_degraded 应变为 1（此测试改红）。
    assert r.n_degraded == 0, "当前局限：合并掩盖了第二句的低重叠"


# ── 审视 F4：降级吞句末标点，中间句降级致后续粘连 ──


def test_verify_degradation_preserves_sentence_separator() -> None:
    """降级文本应保留句末标点，避免中间句降级后下一句粘连（审视 F4）。

    问题：降级 span end=m.end() 含句末分隔符（。！？），但降级文本"无法确认[n]"
    不含 → 中间句降级时分隔符被吞，下一句直接拼到降级标记后成病句。
    修复：降级文本末尾补回原句末标点（或 span 收缩到分隔符前）。

    场景：'营收100万[1]。利润大增[2]。现金流健康[3]。' 中间句[2]降级。
    修复后应为 '...营收100万[1]。根据检索结果无法确认[2]<标点>现金流健康[3]。'
    —— 降级标记与"现金流健康"之间必须有标点分隔。
    """
    hits = [
        _hit("c1", 0.9, "营收100万"),
        _hit("c2", 0.8, "完全无关的天气"),
        _hit("c3", 0.7, "现金流健康"),
    ]
    answer = "营收100万[1]。利润大增[2]。现金流健康[3]。"
    r = verify_answer(answer, hits)
    assert r.n_degraded == 1
    assert "无法确认" in r.answer
    # 核心断言：降级标记后必须有标点分隔，不能与下一句粘连
    # 旧 bug 产出 '无法确认[2]现金流健康' —— 禁止这种粘连
    assert "无法确认[2]现金流" not in r.answer
    assert "无法确认[2]" not in r.answer or r.answer.index("无法确认[2]") < r.answer.index(
        "现金流健康"
    )
    # 更直接：降级标记后紧跟的应是标点（。！？）或文本尾，不能是字母/汉字
    import re

    m = re.search(r"无法确认\[2?\](.?)", r.answer)
    assert m is not None
    following = m.group(1)
    assert following in ("。", "！", "？", "！", "。", "？", "\n", ""), (
        f"降级标记后应为标点，实得 {following!r}"
    )


def test_verify_degradation_preserves_newline_separator() -> None:
    """F4 补充：换行符 \\n 作分隔符时降级也应保留（审视 nit-3）。

    分句正则含 \\n，中间句以换行分隔时降级若吞 \\n 会导致两段粘连。
    """
    hits = [
        _hit("c1", 0.9, "营收100万"),
        _hit("c2", 0.8, "完全无关"),
        _hit("c3", 0.7, "现金流健康"),
    ]
    answer = "营收100万[1]。\n利润大增[2]。\n现金流健康[3]。"
    r = verify_answer(answer, hits)
    assert r.n_degraded == 1
    # 换行应被保留，不出现降级标记与下一句直接粘连
    assert "无法确认[2]现金流" not in r.answer
