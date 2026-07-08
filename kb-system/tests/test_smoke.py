"""M0 冒烟测试。

目的：证明 CI 的 pytest 链路可跑通（v2 §1.3 DoD #4）。
不依赖任何外部服务（Docker/网络/GPU），只验证 retrieval 模块自身逻辑。

后续阶段（M4+）在此目录追加检索/生成质量门禁测试（RAGAS/DeepEval）。
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from retrieval.main import app

client = TestClient(app)


def test_health_ok() -> None:
    """GET /health 返回 200 且 status=ok。"""
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["app"] == "kb-system retrieval"
    assert body["version"] == "0.1.0"
    assert body["uptime_s"] >= 0


def test_root() -> None:
    """GET / 返回服务自描述。"""
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.json()
    assert body["app"] == "kb-system retrieval"
    assert "health" in body
