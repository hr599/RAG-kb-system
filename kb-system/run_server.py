"""host-run 启动器：加载 .env.hostrun 覆盖 .env 的 Docker 内部域名，再起 uvicorn。

背景：.env 用容器内域名（postgres/milvus/...），宿主机直连需 .env.hostrun 的 localhost 覆盖。
pydantic-settings 优先级：进程环境变量 > .env 文件。本脚本在 import retrieval 之前把
.env.hostrun 注入 os.environ，确保覆盖生效。

用法：uv run python run_server.py
"""
import os
import sys
from pathlib import Path

# 在 import 任何项目模块之前，解析 .env.hostrun（bash export 格式，值可能带引号）
env_path = Path(__file__).parent / ".env.hostrun"
for line in env_path.read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if line.startswith("export "):
        rest = line[len("export ") :]
        key, _, val = rest.partition("=")
        val = val.strip().strip("'").strip('"')
        os.environ[key.strip()] = val

# 校验关键覆盖已生效（防止 .env.hostrun 路径错或语法错导致静默回退 .env）
for check_key, expect_contains in [
    ("MILVUS_HOST", "localhost"),
    ("DATABASE_URL", "localhost"),
]:
    actual = os.environ.get(check_key, "")
    if expect_contains not in actual:
        print(f"[run_server] 警告：{check_key}={actual!r} 未含 {expect_contains!r}，"
              "可能仍在用 .env 的容器内域名", file=sys.stderr)

# 必须在 .env.hostrun 注入 os.environ 之后 import（否则 Settings 读到 .env 的容器内域名）
import uvicorn  # noqa: E402

if __name__ == "__main__":
    # 单进程（不开 reload）——reload 会 spawn 子进程重新 import，env 注入路径要重新保证；
    # 开发改代码后手动重启即可。host=0.0.0.0 让本机其他工具能连。
    uvicorn.run("retrieval.main:app", host="0.0.0.0", port=8000)
