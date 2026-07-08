"""GitHub 仓库连接器（v2 §2.1）。

拉取高星项目的 docs + 部分源码文件（代码 + 技术文档，grep 路径测试用）。
途径：GitHub API（contents 接口）遍历 repo 文件树，raw 下载。
cursor：已处理的 (repo, path) 序号。

目标量：50 文件（v2.1）。
GitHub API 未认证限 60 req/h，建议配 GITHUB_TOKEN 提至 5000/h。

公开语料铁律：高星开源项目文档均为公开。
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator

import httpx

from ingest.connectors.base import BaseConnector, RawDoc
from ingest.connectors.http_util import USER_AGENT

logger = logging.getLogger(__name__)

API = "https://api.github.com"
RAW = "https://raw.githubusercontent.com"

# 高星项目候选（docs 丰富的）——可扩展
DEFAULT_REPOS = [
    "microsoft/vscode-docs",
    "facebook/react",
    "vuejs/docs",
    "kubernetes/website",
    "rust-lang/book",
    "python/cpython",
    "pytorch/pytorch",
]

# 目标扩展名：文档为主 + 少量代码
TARGET_EXTS = {".md", ".rst", ".txt", ".py", ".ts", ".js"}


class GithubConnector(BaseConnector):
    source = "github"
    min_request_interval = 0.3

    def __init__(self, *, repos: list[str] | None = None, **kwargs) -> None:  # type: ignore[no-untyped-def]
        super().__init__(**kwargs)
        self.repos = repos or DEFAULT_REPOS
        self.token = os.getenv("GITHUB_TOKEN")

    def _auth_headers(self) -> dict[str, str]:
        h = {"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def _list_tree(self, repo: str) -> list[dict]:
        """取 repo 默认分支的全部文件树。"""
        # 先取默认分支
        with httpx.Client(timeout=30.0, headers=self._auth_headers()) as client:
            meta = client.get(f"{API}/repos/{repo}")
            meta.raise_for_status()
            default_branch = meta.json().get("default_branch", "main")
            tree_resp = client.get(f"{API}/repos/{repo}/git/trees/{default_branch}?recursive=1")
            tree_resp.raise_for_status()
        tree = tree_resp.json().get("tree", [])
        return [t for t in tree if t.get("type") == "blob"]

    def fetch(self, resume_from: str | int | None, limit: int | None) -> Iterator[RawDoc]:
        """遍历 repos 的文件树，下载目标扩展名文件。cursor = 已处理文件数。"""
        yielded = 0
        seen = 0
        skip = int(resume_from) if resume_from is not None else 0

        for repo in self.repos:
            if limit is not None and yielded >= limit:
                break
            self.throttle()
            try:
                blobs = self._list_tree(repo)
            except httpx.HTTPError as e:
                logger.warning("取 %s 文件树失败: %s", repo, e)
                continue

            for blob in blobs:
                if limit is not None and yielded >= limit:
                    break
                path = blob.get("path", "")
                ext = "." + path.rsplit(".", 1)[-1] if "." in path else ""
                if ext not in TARGET_EXTS:
                    continue
                if seen < skip:
                    seen += 1
                    continue
                seen += 1

                # raw 下载
                parts = repo.split("/")
                raw_url = f"{RAW}/{parts[0]}/{parts[1]}/HEAD/{path}"
                self.throttle()
                try:
                    with httpx.Client(timeout=30.0, headers={"User-Agent": USER_AGENT}) as client:
                        resp = client.get(raw_url)
                        resp.raise_for_status()
                        content = resp.content
                except httpx.HTTPError as e:
                    logger.debug("跳过 %s/%s: %s", repo, path, e)
                    continue

                yielded += 1
                yield RawDoc(
                    content=content,
                    source="github",
                    ext=ext.lstrip("."),
                    mime="text/plain",
                    source_uri=raw_url,
                    meta={"cursor": seen, "repo": repo, "path": path},
                )


def main() -> int:
    from ingest.connectors.cli_util import run_cli

    return run_cli(
        connector_cls=GithubConnector,
        default_limit=50,
        description="GitHub 文档/代码连接器（50 文件）",
    )


if __name__ == "__main__":
    raise SystemExit(main())
