"""eval/run_eval 的 compute_metrics 纯函数测试（审视 A2）+ smoke 集质量校验（审视 A3）。

不连外部服务：直接构造 mock hits，验证 doc+chunk 双粒度指标计算正确。
重点验：doc 粒度比 chunk 粒度宽松（同一 doc 多 chunk 命中，doc 算一次，chunk 各算）。
"""

from __future__ import annotations

from pathlib import Path

from eval.run_eval import (
    _load_golden,
    _ranked_from_hits,
    compute_metrics,
    evaluate_gates,
    extract_trap_refused_flags,
)

_SMOKE = Path(__file__).parent.parent / "eval" / "golden" / "smoke.jsonl"


class _MockHit:
    """模拟 RetrievedChunk（只需 doc_id / chunk_id 两个字段）。"""

    def __init__(self, chunk_id: str, doc_id: str) -> None:
        self.chunk_id = chunk_id
        self.doc_id = doc_id


def test_ranked_from_hits_dedup_docs_not_chunks() -> None:
    """doc 去重保序；chunk 不去重保序（审视 A2 核心区分）。"""
    hits = [
        _MockHit("c1", "dA"),
        _MockHit("c2", "dA"),  # 同 doc 不同 chunk
        _MockHit("c3", "dB"),
    ]
    docs, chunks = _ranked_from_hits(hits)
    assert docs == ["dA", "dB"]  # 去重
    assert chunks == ["c1", "c2", "c3"]  # 不去重


def test_compute_metrics_doc_looser_than_chunk() -> None:
    """A2 关键用例：命中同 doc 的另一 chunk，doc 粒度算命中但 chunk 粒度不算。

    场景：gold chunk = c1（doc dA），retrieve 命中 c2（也属 dA 但非 gold chunk）。
    doc 粒度：dA 命中 → recall=1.0；chunk 粒度：c1 未命中 → recall=0.0。
    这正是 doc 粒度过松、需补 chunk 粒度的证据。
    """
    golden = [{"qid": "q1", "query": "x", "gold_doc_ids": ["dA"], "gold_chunk_ids": ["c1"]}]
    # retrieve 命中了 dA 的 c2（非 gold 的 c1）
    per_query_hits = [[_MockHit("c2", "dA")]]
    m = compute_metrics(golden, per_query_hits, k=10)
    assert m["recall@10_doc"] == 1.0  # dA 命中
    assert m["recall@10_chunk"] == 0.0  # c1 未命中
    assert m["mrr_doc"] == 1.0
    assert m["mrr_chunk"] == 0.0


def test_compute_metrics_exact_chunk_hit() -> None:
    """精确命中 gold chunk：doc 与 chunk 粒度都命中。"""
    golden = [{"qid": "q1", "query": "x", "gold_doc_ids": ["dA"], "gold_chunk_ids": ["c1"]}]
    per_query_hits = [[_MockHit("c1", "dA")]]
    m = compute_metrics(golden, per_query_hits, k=10)
    assert m["recall@10_doc"] == 1.0
    assert m["recall@10_chunk"] == 1.0
    assert m["mrr_doc"] == 1.0
    assert m["mrr_chunk"] == 1.0
    assert m["ndcg@10_doc"] == 1.0
    assert m["ndcg@10_chunk"] == 1.0


def test_compute_metrics_ndcg_reflects_position() -> None:
    """nDCG 反映排序位置：gold 在第二位 < 第一位。"""
    golden = [{"qid": "q1", "query": "x", "gold_doc_ids": ["dB"], "gold_chunk_ids": ["c2"]}]
    # gold 在 rank 2
    per_query_hits = [[_MockHit("c1", "dA"), _MockHit("c2", "dB")]]
    m = compute_metrics(golden, per_query_hits, k=10)
    assert m["ndcg@10_doc"] < 1.0  # 非首位
    assert m["ndcg@10_chunk"] < 1.0
    # recall 仍为 1（都在 top-10）
    assert m["recall@10_doc"] == 1.0


def test_compute_metrics_multi_query_aggregation() -> None:
    """多 query 聚合：均值。"""
    golden = [
        {"qid": "q1", "query": "x", "gold_doc_ids": ["dA"], "gold_chunk_ids": ["c1"]},
        {"qid": "q2", "query": "y", "gold_doc_ids": ["dB"], "gold_chunk_ids": ["c3"]},
    ]
    per_query_hits = [
        [_MockHit("c1", "dA")],  # 命中
        [_MockHit("c9", "dZ")],  # 未命中
    ]
    m = compute_metrics(golden, per_query_hits, k=10)
    assert m["recall@10_doc"] == 0.5  # 1/2
    assert m["recall@10_chunk"] == 0.5
    assert m["n"] == 2


def test_compute_metrics_empty_chunk_gold_not_counted_as_miss() -> None:
    """§5.29 审视 B1：navigation 型（gold_chunk_ids=[]）不应被当 chunk recall=0 拉低门禁。

    空 chunk gold = 该粒度 N/A（标准 IR 实践），只参与 doc 粒度。否则混入主集喂 run_eval
    会机械压低 chunk 均值，与检索质量无关地恒挂门禁（本 bug 的修复回归护栏）。
    """
    golden = [
        # navigation：只有 doc gold，chunk gold 空
        {"qid": "nav1", "query": "标题", "gold_doc_ids": ["dA"], "gold_chunk_ids": []},
        # information：doc + chunk gold 都有，且都命中
        {"qid": "inf1", "query": "句子", "gold_doc_ids": ["dB"], "gold_chunk_ids": ["c2"]},
    ]
    per_query_hits = [
        [_MockHit("c1", "dA")],  # nav：doc dA 命中（chunk 不参与）
        [_MockHit("c2", "dB")],  # info：doc+chunk 都命中
    ]
    m = compute_metrics(golden, per_query_hits, k=10)
    # doc 粒度：两行都有 doc gold，都命中 → 1.0（n_doc=2）
    assert m["recall@10_doc"] == 1.0
    assert m["n_doc"] == 2
    # chunk 粒度：只 inf1 参与（nav 空 chunk gold 被跳过），命中 → 1.0 而非 0.5（n_chunk=1）
    assert m["recall@10_chunk"] == 1.0
    assert m["mrr_chunk"] == 1.0
    assert m["n_chunk"] == 1
    assert m["n"] == 2  # 总行数仍是 2


def test_compute_metrics_omits_chunk_keys_when_no_chunk_gold() -> None:
    """§5.29 二轮审视：某粒度无任何 gold 行 → 省略该粒度键（走门禁 N/A），不发 mean([])=0.0。

    纯 navigation 文件（全部 gold_chunk_ids=[]）时 chunk 三键应缺失，evaluate_gates 据缺键
    判 N/A 而非把 0.0 当真值硬挂 recall@10_chunk 门禁。
    """
    golden = [
        {"qid": "nav1", "query": "标题A", "gold_doc_ids": ["dA"], "gold_chunk_ids": []},
        {"qid": "nav2", "query": "标题B", "gold_doc_ids": ["dB"], "gold_chunk_ids": []},
    ]
    per_query_hits = [[_MockHit("c1", "dA")], [_MockHit("c2", "dB")]]
    m = compute_metrics(golden, per_query_hits, k=10)
    assert m["n_chunk"] == 0
    assert m["recall@10_doc"] == 1.0  # doc 粒度正常
    # chunk 三键缺失（N/A），不发 0.0
    assert "recall@10_chunk" not in m
    assert "mrr_chunk" not in m
    assert "ndcg@10_chunk" not in m
    # 门禁据缺键判 N/A：chunk 门禁被跳过，doc 无门禁 → overall 走 n_evaluated==0 兜底
    gate = evaluate_gates(m)
    assert gate.get("recall@10_chunk_passed") is None  # N/A 非 False


def test_smoke_no_duplicate_queries() -> None:
    """A3：已提交 smoke 集不得有重复 query（避免歧义虚高）。

    github 等源文档头部模板相同会抽出相同 query 绑不同 gold，致 doc 粒度虚高。
    _build_smoke 已加去重；此测试守护已提交的 smoke.jsonl 不含重复。
    """
    if not _SMOKE.exists():
        # 审视 I3：文件缺失应显式 skip，而非静默 return（静默会被计为 passed，假绿）
        import pytest

        pytest.skip("smoke.jsonl 不存在（CI 环境可能无）")
    golden = _load_golden(_SMOKE)
    queries = [row["query"] for row in golden]
    dupes = {q for q in queries if queries.count(q) > 1}
    assert not dupes, f"smoke 集含重复 query（应去重）：{dupes}"


def test_smoke_has_chunk_gold_ids() -> None:
    """A2 配套：smoke 集每条须含 gold_chunk_ids（chunk 粒度评估前提）。"""
    if not _SMOKE.exists():
        import pytest

        pytest.skip("smoke.jsonl 不存在（CI 环境可能无）")
    golden = _load_golden(_SMOKE)
    for row in golden:
        assert "gold_chunk_ids" in row and row["gold_chunk_ids"], (
            f"{row.get('qid')} 缺 gold_chunk_ids"
        )


# ── Phase 2b：门禁阈值判定（run_eval 双模式配套）──


def test_evaluate_gates_all_pass() -> None:
    """所有检索指标达标 → overall_passed=True。"""
    metrics = {
        "recall@10_chunk": 0.92,
        "mrr_chunk": 0.78,
        "ndcg@10_chunk": 0.85,
        "refusal_accuracy": 0.95,
    }
    result = evaluate_gates(metrics)
    assert result["recall@10_chunk_passed"] is True  # 0.92 >= 0.90
    assert result["mrr_chunk_passed"] is True  # 0.78 >= 0.75
    assert result["overall_passed"] is True


def test_evaluate_gates_recall_fail() -> None:
    """recall@10 不达标（<0.90）→ overall_passed=False。"""
    metrics = {
        "recall@10_chunk": 0.85,  # 低于 0.90
        "mrr_chunk": 0.78,
        "ndcg@10_chunk": 0.85,
        "refusal_accuracy": 0.95,
    }
    result = evaluate_gates(metrics)
    assert result["recall@10_chunk_passed"] is False
    assert result["overall_passed"] is False


def test_evaluate_gates_refusal_fail() -> None:
    """拒答率不达标（<0.90）→ overall_passed=False。"""
    metrics = {
        "recall@10_chunk": 0.92,
        "mrr_chunk": 0.78,
        "ndcg@10_chunk": 0.85,
        "refusal_accuracy": 0.80,  # 低于 0.90
    }
    result = evaluate_gates(metrics)
    assert result["refusal_accuracy_passed"] is False
    assert result["overall_passed"] is False


# ── 审视 B2：拒答率从 golden 陷阱集计算 + 门禁接入 main ──


def test_refusal_accuracy_computed_from_traps() -> None:
    """B2：extract_trap_refused_flags 从 type=refusal-trap 的 golden 行提取 refused 标志。

    审视复审 nit：原测试复制了 run_eval 的提取逻辑（list comprehension），无法防字段名
    拼错。改用真函数 extract_trap_refused_flags 单测。
    """
    from eval.metrics import refusal_accuracy

    golden = [
        {"qid": "q1", "query": "x", "gold_doc_ids": ["dA"], "gold_chunk_ids": ["c1"]},
        {
            "qid": "trap1",
            "query": "y",
            "gold_doc_ids": [],
            "gold_chunk_ids": [],
            "type": "refusal-trap",
        },
        {
            "qid": "trap2",
            "query": "z",
            "gold_doc_ids": [],
            "gold_chunk_ids": [],
            "type": "refusal-trap",
        },
        {
            "qid": "trap3",
            "query": "w",
            "gold_doc_ids": [],
            "gold_chunk_ids": [],
            "type": "refusal-trap",
        },
    ]
    per_query_refused = [False, True, True, False]  # trap1/trap2 拒答，trap3 未拒（幻觉）
    trap_flags = extract_trap_refused_flags(golden, per_query_refused)
    assert trap_flags == [True, True, False]
    assert refusal_accuracy(trap_flags) == 2 / 3  # 0.667


def test_extract_trap_refused_flags_supports_expected_denied_field() -> None:
    """extract 也认 expected_denied 字段（ANNOTATION_GUIDE 替代标记）。"""
    golden = [
        {
            "qid": "trap1",
            "query": "y",
            "gold_doc_ids": [],
            "gold_chunk_ids": [],
            "expected_denied": True,
        },
        {"qid": "q1", "query": "x", "gold_doc_ids": ["dA"], "gold_chunk_ids": ["c1"]},
    ]
    per_query_refused = [True, False]
    flags = extract_trap_refused_flags(golden, per_query_refused)
    assert flags == [True]  # 只 trap1 被提取


def test_extract_trap_refused_flags_empty_when_no_traps() -> None:
    """无 trap 集 → 返回空列表（run_eval 据此 N/A 跳过拒答率门禁）。"""
    golden = [{"qid": "q1", "query": "x", "gold_doc_ids": ["dA"], "gold_chunk_ids": ["c1"]}]
    flags = extract_trap_refused_flags(golden, [False])
    assert flags == []


def test_evaluate_gates_missing_key_is_na_not_fail() -> None:
    """审视复审残留：缺失键 = N/A（跳过），不 fail-close 成 0.0。

    场景：smoke 集无 refusal-trap → metrics 无 refusal_accuracy 键。
    --gate 不应因此强制失败（「无数据」≠「指标差」）。
    """
    metrics = {
        "recall@10_chunk": 0.92,
        "mrr_chunk": 0.78,
        "ndcg@10_chunk": 0.85,
        # 故意不传 refusal_accuracy（模拟无 trap 集）
    }
    result = evaluate_gates(metrics)
    assert result["refusal_accuracy"] == "N/A"
    assert result["refusal_accuracy_passed"] is None
    assert result["overall_passed"] is True  # 缺失不导致失败


def test_evaluate_gates_all_missing_fails() -> None:
    """审视第三轮：空 metrics（全 N/A）不应误过门禁。

    第二轮 N/A 修复的副作用：所有键缺失时 overall_passed 保持初始 True。
    修复：n_evaluated==0 时强制 overall_passed=False（至少评估过一项才允许 pass）。
    """
    result = evaluate_gates({})
    assert result["overall_passed"] is False  # 空 metrics 不能过门禁
    # 所有键都是 N/A
    assert result["recall@10_chunk"] == "N/A"
    assert result["refusal_accuracy"] == "N/A"


def test_gates_constant_has_spec_thresholds() -> None:
    """B2：GATES 常量含设计 §8.2 的门禁阈值。"""
    from eval.run_eval import GATES

    assert GATES["recall@10_chunk"] == 0.90
    assert GATES["mrr_chunk"] == 0.75
    assert GATES["refusal_accuracy"] == 0.90


# ── 审视第四轮：k 键漂移假绿 + extract 长度守卫 ──


def test_evaluate_gates_k_mismatch_key_is_na() -> None:
    """审视第四轮 4轮-1：--k != 10 时 compute_metrics 产 recall@{k}_chunk（非 @10），

    GATES 找 recall@10_chunk → 键缺失 → N/A。此测试锁定该行为（main 已加 k==10 守卫
    在 --gate 时报错，但 evaluate_gates 纯函数本身应正确标 N/A 而非崩溃）。
    """
    metrics = {
        "recall@5_chunk": 0.92,  # k=5 的键，GATES 找 recall@10_chunk 找不到
        "mrr_chunk": 0.78,
    }
    result = evaluate_gates(metrics)
    assert result["recall@10_chunk"] == "N/A"  # 键漂移
    assert result["recall@10_chunk_passed"] is None
    # mrr_chunk 仍能评估（键名无 k）
    assert result["mrr_chunk_passed"] is True


def test_extract_trap_refused_flags_raises_on_length_mismatch() -> None:
    """审视第四轮：extract 对长度不一致报 ValueError（防索引越界静默错位）。"""
    golden = [{"qid": "q1"}, {"qid": "q2"}]
    per_query_refused = [True]  # 比 golden 短
    import pytest

    with pytest.raises(ValueError, match="长度不一致"):
        extract_trap_refused_flags(golden, per_query_refused)


# ── 整体审视 E1：main() 退出码路径测试（防假绿，CI 信号源最后一公里）──
# 问题：evaluate_gates/compute_metrics 纯函数已测，但 main() 本身零测试。删掉 main 里
# 的 --k 10 强制守卫 / 把 return 2 改 return 0（门禁失败不阻断），所有现有测试仍绿——
# 门禁 exit code 是 CI 挂 PR 的唯一信号，必须测。用 monkeypatch 替换 run_eval 函数绕过
# 外部服务（Milvus/ES/TEI），直接断言 main(argv) 返回值。


def _write_golden(tmp_path) -> Path:  # type: ignore[no-untyped-def]
    """写一条最小 golden jsonl 到 tmp_path（main 需要可读文件）。"""
    p = tmp_path / "g.jsonl"
    p.write_text(
        '{"qid":"q1","query":"x","gold_doc_ids":["dA"],"gold_chunk_ids":["c1"]}\n',
        encoding="utf-8",
    )
    return p


def test_main_gate_fails_exits_2(monkeypatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """E1：指标低于门禁阈值 → main 返回 2（CI 据此阻断 PR）。

    防"把 return 2 改成 return 0"的假绿：若门禁失败不阻断，此测试变红。
    """
    import eval.run_eval as run_eval_mod

    golden_path = _write_golden(tmp_path)
    # run_eval 故意返回低分（recall 0.5 < 0.90 门禁）→ 门禁失败
    monkeypatch.setattr(
        run_eval_mod,
        "run_eval",
        lambda golden, k=10, hyde_mode="off": {"recall@10_chunk": 0.5, "mrr_chunk": 0.5, "n": 1},
    )
    rc = run_eval_mod.main(["--golden", str(golden_path), "--k", "10", "--gate"])
    assert rc == 2


def test_main_gate_pass_exits_0(monkeypatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """E1：指标全达标 → main 返回 0（门禁通过）。

    防"门禁判定逻辑被破坏后无感"：达标应返回 0，删 evaluate_gates 调用或破坏 overall_passed
    语义会让此测试变红。
    """
    import eval.run_eval as run_eval_mod

    golden_path = _write_golden(tmp_path)
    monkeypatch.setattr(
        run_eval_mod,
        "run_eval",
        lambda golden, k=10, hyde_mode="off": {
            "recall@10_chunk": 0.95,
            "mrr_chunk": 0.85,
            "ndcg@10_chunk": 0.85,
            "n": 1,
        },
    )
    rc = run_eval_mod.main(["--golden", str(golden_path), "--k", "10", "--gate"])
    assert rc == 0


def test_main_gate_k_not_10_exits_2(monkeypatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """E1：--gate 配 --k 非 10 → main 返回 2（k 漂移守卫，防键名漂移假绿）。

    GATES 锁 recall@10_chunk，--k 5 会产 recall@5_chunk → 键漂移 → 全 N/A 被跳过。
    main 在 --gate 时强制 --k 10。此测试锁定 k 守卫存在——删了这 6 行守卫，
    k=5 --gate 会进入 run_eval 产 recall@5_chunk，随后 evaluate_gates 因键名漂移全 N/A，
    n_evaluated=0 → overall=False → 仍 return 2，但路径不同（空兜底而非 k 守卫）。
    为区分：此测试让 mock run_eval 仍产 @10 键（不随 k 变），验证是 k 守卫本身拦下，
    而非靠 run_eval 产漂移键间接触发空兜底。
    """
    import eval.run_eval as run_eval_mod

    golden_path = _write_golden(tmp_path)
    # mock 不随 k 变键名 → 若 k 守卫被删，evaluate_gates 会看到 @10 键且全达标 → overall=True
    # → return 0（而非 2）→ 此测试变红。故此测试能区分"k 守卫拦截"vs"靠空兜底间接触发"。
    monkeypatch.setattr(
        run_eval_mod,
        "run_eval",
        lambda golden, k=10, hyde_mode="off": {"recall@10_chunk": 0.95, "mrr_chunk": 0.85, "n": 1},
    )
    rc = run_eval_mod.main(["--golden", str(golden_path), "--k", "5", "--gate"])
    assert rc == 2


def test_main_no_gate_exits_0(monkeypatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """E1：不带 --gate → 只报指标不做门禁判定，无论指标好坏都返回 0。

    守护 --gate 是门禁的唯一触发点：无 --gate 时不应因指标低而 exit 2。
    """
    import eval.run_eval as run_eval_mod

    golden_path = _write_golden(tmp_path)
    monkeypatch.setattr(
        run_eval_mod,
        "run_eval",
        lambda golden, k=10, hyde_mode="off": {"recall@10_chunk": 0.0, "mrr_chunk": 0.0, "n": 1},
    )
    rc = run_eval_mod.main(["--golden", str(golden_path), "--k", "10"])
    assert rc == 0


# ── §5.24 退出码三段区分：补 return 1 / return 3 测试覆盖 ──
# E1 原测试漏了 golden 缺失（return 1）分支；本轮加基础设施异常（return 3）。
# 约定：0=成功 / 1=输入配置错误 / 2=门禁失败 / 3=基础设施不可达


def test_main_golden_missing_exits_1(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """§5.24：golden 文件不存在 → return 1（输入/配置错误）。

    E1 原测试都用 _write_golden 造合法文件，漏了 :286-288 的文件缺失分支。
    """
    import eval.run_eval as run_eval_mod

    missing = tmp_path / "does_not_exist.jsonl"
    rc = run_eval_mod.main(["--golden", str(missing), "--k", "10"])
    assert rc == 1


def test_main_infra_error_exits_3(monkeypatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """§5.24：基础设施异常（连不上栈）→ return 3，与门禁失败（2）区分。

    让 CI 能区分"评估没跑成（栈挂了）"vs"评估跑了但门禁没过（return 2）"。
    """
    import httpx

    import eval.run_eval as run_eval_mod

    golden_path = _write_golden(tmp_path)

    def _raise_infra(golden, k=10, hyde_mode="off"):  # type: ignore[no-untyped-def]
        raise httpx.ConnectError("Milvus unreachable")

    monkeypatch.setattr(run_eval_mod, "run_eval", _raise_infra)
    rc = run_eval_mod.main(["--golden", str(golden_path), "--k", "10", "--gate"])
    assert rc == 3


def test_main_programming_error_not_caught_as_infra(monkeypatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """§5.24：编程 bug（ValueError 等）不被误判为基础设施 → 冒泡（非 return 3）。

    防假绿：若把 _INFRA_EXC 写得太宽（含 ValueError），编程 bug 会被吞成 return 3。
    """
    import eval.run_eval as run_eval_mod

    golden_path = _write_golden(tmp_path)

    def _raise_bug(golden, k=10, hyde_mode="off"):  # type: ignore[no-untyped-def]
        raise ValueError("programming bug")

    monkeypatch.setattr(run_eval_mod, "run_eval", _raise_bug)
    import pytest

    with pytest.raises(ValueError):
        run_eval_mod.main(["--golden", str(golden_path), "--k", "10"])


# 问题：value >= threshold 对 str/None 抛 TypeError（崩溃），对 NaN 返回 False（静默误判 fail），
# 对 inf 返回 True（静默误判 pass）。生产路径 compute_metrics 用 round 保证有限 float，但未来
# RAGAS 集成或 CI 聚合多源结果时可能注入脏值。修法：_is_finite_metric 守卫，非有限数值
# （str/None/bool/NaN/inf/-inf）统一视为 N/A。机理经 Python 3 实跑验证（审视第 2 轮纠正）。


def test_evaluate_gates_non_numeric_value_is_na() -> None:
    """R4：键存在但值是脏数据（str/NaN）→ 视为 N/A，不崩溃也不误判。

    场景：CI 聚合脚本拼了多个来源的 metrics dict，某来源误塞了字符串值。
    机理（Python 3 实跑验证）：str/None 与 float 的 >= 比较抛 TypeError（崩溃）；
    NaN 与 float 比较返回 False（会被当 fail-close 误判指标差）。守卫统一拦截为 N/A（无数据≠指标差）。
    """
    import math

    metrics = {
        "recall@10_chunk": "nan",  # 字符串脏值（无守卫则 >= 抛 TypeError）
        "mrr_chunk": float("nan"),  # NaN float（无守卫则 >= 返 False 误判 fail）
        "refusal_accuracy": 0.95,  # 正常 float
    }
    result = evaluate_gates(metrics)
    # 字符串值 → N/A（守卫拦截，不抛 TypeError 也不落 fail-close 陷阱）
    assert result["recall@10_chunk"] == "N/A"
    assert result["recall@10_chunk_passed"] is None
    # NaN 也视为 N/A（NaN 与任何值比较都 False，但语义上应是"无数据"）
    assert result["mrr_chunk"] == "N/A"
    assert result["mrr_chunk_passed"] is None
    # 正常 float 仍正常评估
    assert result["refusal_accuracy_passed"] is True
    # overall 不受脏值影响（有 1 项正常评估且达标 → True）
    assert result["overall_passed"] is True
    # 确认不是 NaN 泄漏
    assert not isinstance(result["recall@10_chunk"], float) or not math.isnan(
        result["recall@10_chunk"]
    )


def test_evaluate_gates_inf_value_is_na() -> None:
    """审视复审：inf/-inf 视为 N/A（函数名 _is_finite_metric 暗示 finite，须挡 inf）。

    原 R4 实现用 not math.isnan 只挡 NaN，漏 inf——inf >= 0.90 为 True 会被误判达标。
    改 math.isfinite 后一并挡掉。此测试锁定该行为（删 isfinite 改回 isnan 会变红）。
    """
    metrics = {
        "recall@10_chunk": float("inf"),  # inf 会被 >= 0.90 判 True（误达标）
        "mrr_chunk": 0.85,
    }
    result = evaluate_gates(metrics)
    assert result["recall@10_chunk"] == "N/A"  # inf 被守卫挡下，不泄漏
    assert result["recall@10_chunk_passed"] is None
    assert result["mrr_chunk_passed"] is True
    assert result["overall_passed"] is True


def test_evaluate_gates_none_value_is_na() -> None:
    """R4：值为 None → 视为 N/A（防 'None >= 0.90' TypeError）。

    场景：run_faithfulness 对某指标返回 None（评估失败），聚合进 metrics。
    """
    metrics = {
        "recall@10_chunk": None,
        "mrr_chunk": 0.85,
    }
    result = evaluate_gates(metrics)
    assert result["recall@10_chunk"] == "N/A"
    assert result["recall@10_chunk_passed"] is None
    assert result["mrr_chunk_passed"] is True
    assert result["overall_passed"] is True


# ── §5.25 D1：grep 专项准确率（compute_grep_accuracy）──
from eval.run_eval import compute_grep_accuracy  # noqa: E402


def test_compute_grep_accuracy_all_hit() -> None:
    """grep 类查询全命中 → accuracy=1.0。"""
    golden = [
        {"qid": "g1", "type": "code-identifier", "gold_chunk_ids": ["c1"]},
        {"qid": "g2", "type": "alphanumeric-code", "gold_chunk_ids": ["c2"]},
    ]
    hits = [[_MockHit("c1", "d1")], [_MockHit("c2", "d2")]]
    assert compute_grep_accuracy(golden, hits) == 1.0


def test_compute_grep_accuracy_partial() -> None:
    """2 条 grep 查询命中 1 条 → accuracy=0.5。"""
    golden = [
        {"qid": "g1", "type": "code-identifier", "gold_chunk_ids": ["c1"]},
        {"qid": "g2", "type": "alphanumeric-code", "gold_chunk_ids": ["c2"]},
    ]
    # g1 命中 c1，g2 未命中（hits 是 c3）
    hits = [[_MockHit("c1", "d1")], [_MockHit("c3", "d3")]]
    assert compute_grep_accuracy(golden, hits) == 0.5


def test_compute_grep_accuracy_no_grep_rows_returns_none() -> None:
    """golden 无 grep 类行（全是 informational）→ None（门禁走 N/A）。"""
    golden = [
        {"qid": "q1", "type": "informational", "gold_chunk_ids": ["c1"]},
        {"qid": "q2", "type": "navigational", "gold_chunk_ids": ["c2"]},
    ]
    hits = [[_MockHit("c1", "d1")], [_MockHit("c2", "d2")]]
    assert compute_grep_accuracy(golden, hits) is None


def test_compute_grep_accuracy_ignores_non_grep_rows() -> None:
    """只对 grep 类行算，informational 行不计入分母。"""
    golden = [
        {"qid": "g1", "type": "code-identifier", "gold_chunk_ids": ["c1"]},
        {"qid": "i1", "type": "informational", "gold_chunk_ids": ["c_missing"]},
    ]
    hits = [[_MockHit("c1", "d1")], [_MockHit("c_other", "d2")]]
    # grep 类 1/1 = 1.0（informational 不算）
    assert compute_grep_accuracy(golden, hits) == 1.0


def test_grep_accuracy_gate_in_gates() -> None:
    """D1：GATES 含 grep_accuracy=0.95（设计 §8.2 ≥95%）。"""
    from eval.run_eval import GATES

    assert GATES["grep_accuracy"] == 0.95
