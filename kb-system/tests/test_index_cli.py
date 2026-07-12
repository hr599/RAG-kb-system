"""index.cli main() 退出码测试（§5.24 三段区分）。

index.cli.main 的核心路径（index/batch/refresh-acl）都连外部服务，无法在离线单测跑。
这里只测退出码分类逻辑：基础设施异常 → return 3，其余异常 → return 1。
用 monkeypatch 替换 _setup / 业务函数，绕过外部依赖。
"""

from __future__ import annotations

import httpx


def _fake_setup_returns():
    """构造最小可用的 _setup 替身：返回 (SessionLocal, storage, embedder, vs, fts) 全 mock。"""

    class _DummyStore:
        def count(self):
            return 0

        def ensure_collection(self):
            pass

        def ensure_index(self):
            pass

    class _DummySession:
        def __call__(self):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def close(self):
            pass

    return _DummySession(), None, None, _DummyStore(), _DummyStore()


def test_index_cli_reconcile_infra_error_exits_3(monkeypatch) -> None:
    """§5.24：对账时基础设施异常（连不上 Milvus）→ return 3。

    让 cron 能区分"栈挂了（3）"vs"对账不一致（2）"vs"成功（0）"。
    """
    import index.cli as cli_mod

    monkeypatch.setattr(cli_mod, "_setup", lambda args: _fake_setup_returns())
    # reconcile 抛 httpx.ConnectError（基础设施异常）
    monkeypatch.setattr(
        cli_mod,
        "reconcile",
        lambda *a, **k: (_ for _ in ()).throw(httpx.ConnectError("milvus unreachable")),
    )
    monkeypatch.setattr(
        cli_mod,
        "run_reconcile_job",
        lambda *a, **k: (_ for _ in ()).throw(httpx.ConnectError("milvus unreachable")),
    )
    rc = cli_mod.main(["--reconcile"])
    assert rc == 3


def test_index_cli_reconcile_mismatch_exits_2(monkeypatch) -> None:
    """§5.24：对账不一致 → return 2（门禁/对账失败语义）。"""
    import index.cli as cli_mod
    from index.reconcile import ReconcileResult

    monkeypatch.setattr(cli_mod, "_setup", lambda args: _fake_setup_returns())
    monkeypatch.setattr(
        cli_mod,
        "reconcile",
        lambda *a, **k: ReconcileResult(
            pg_indexed=10, milvus=10, es=9, consistent=False, detail="ES 硬核不一致"
        ),
    )
    rc = cli_mod.main(["--reconcile"])
    assert rc == 2


def test_index_cli_programming_error_exits_1(monkeypatch) -> None:
    """§5.24：编程 bug（ValueError）→ return 1，不被误判为基础设施（3）。

    防假绿：若 _INFRA_EXC 写得太宽，编程 bug 会被吞成 return 3。
    """
    import index.cli as cli_mod

    monkeypatch.setattr(cli_mod, "_setup", lambda args: _fake_setup_returns())
    monkeypatch.setattr(
        cli_mod,
        "reconcile",
        lambda *a, **k: (_ for _ in ()).throw(ValueError("programming bug")),
    )
    rc = cli_mod.main(["--reconcile"])
    assert rc == 1
