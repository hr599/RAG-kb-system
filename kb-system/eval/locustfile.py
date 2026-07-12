"""Locust 峰值压测脚本（progress §5.25 D4）。

现有 eval/load_test.py 是 httpx 自写（梯度压测、p95 baseline、零依赖）；
locust 补足持续峰值压测（2×10min 稳态、分布式 worker、Web UI）。

用法（真跑需 retrieval 服务在线 + 装 [load] 组）：
    pip install -e ".[load]"
    locust -f eval/locustfile.py --host http://localhost:8000
    # 无头模式（CI/脚本）：
    locust -f eval/locustfile.py --host http://localhost:8000 \\
        --headless -u 20 -r 2 -t 10m --only-summary

⚠ u_admin 全权限，三层 ACL 几乎不过滤——p95 测的是"无 ACL 成本"上界。
多租户真实峰值分布需另用低权限 user（如 u_rd）混合压测。
"""

from __future__ import annotations

import random

# query 集复用 load_test 的加载逻辑（smoke + grep_smoke）
import sys
from pathlib import Path

from locust import HttpUser, between, task

# 确保 kb-system 根在 sys.path（locust 可能从非 kb-system 目录启动）
_EVAL_DIR = Path(__file__).parent
_KB_ROOT = _EVAL_DIR.parent
if str(_KB_ROOT) not in sys.path:
    sys.path.insert(0, str(_KB_ROOT))

from eval.run_eval import _load_golden  # noqa: E402

_SMOKE = _EVAL_DIR / "golden" / "smoke.jsonl"
_GREP = _EVAL_DIR / "golden" / "grep_smoke.jsonl"

_QUERIES: list[str] = []
for _p in (_SMOKE, _GREP):
    if _p.exists():
        _QUERIES.extend(qa["query"] for qa in _load_golden(_p))
if not _QUERIES:
    _QUERIES = ["测试查询"]  # 兜底（golden 文件缺失时不崩）


class KbUser(HttpUser):
    """模拟知识库检索用户。

    wait_time between(1,3)：用户思考间隔（非连续压满，贴近真实）。
    每个 user 实例独立，locust 控制 spawn rate。
    """

    wait_time = between(1, 3)

    def on_start(self) -> None:
        self.rng = random.Random()

    @task(8)
    def retrieve(self) -> None:
        """权重 8：普通检索（主力场景）。"""
        query = self.rng.choice(_QUERIES)
        self.client.post(
            "/retrieve",
            json={"query": query, "user_id": "u_admin", "top_k": 8, "use_grep": "auto"},
            name="/retrieve",
        )

    @task(2)
    def chat(self) -> None:
        """权重 2：问答（生成，比检索慢，低频）。"""
        query = self.rng.choice(_QUERIES)
        self.client.post(
            "/chat",
            json={"query": query, "user_id": "u_admin", "top_k": 8},
            name="/chat",
        )
