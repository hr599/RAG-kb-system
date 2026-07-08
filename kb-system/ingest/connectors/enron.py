"""Enron 邮件连接器（v2 §2.1）。

Enron 邮件数据集是经典公开语料（CMU 发布），覆盖邮件模态。
途径：下载 maildir 压缩包 → 解压 → 遍历 .eml 文件抽样。
cursor：已处理文件相对路径游标。

目标量：100 封抽样（v2.1）。

公开语料铁律：Enron 数据集为公开研究用，FERC 发布。
"""

from __future__ import annotations

import io
import logging
from collections.abc import Iterator

import httpx

from ingest.connectors.base import BaseConnector, RawDoc
from ingest.connectors.http_util import USER_AGENT

logger = logging.getLogger(__name__)

# Enron maildir 压缩包（CMU 镜像）
MAILDIR_URL = "https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz"
# 为简化用 zip 镜像（若 tar.gz 需 tarfile）；此处支持已下载本地路径优先
DEFAULT_LOCAL_MAILDIR = None


class EnronConnector(BaseConnector):
    source = "enron"
    min_request_interval = 0  # 下载一次后本地遍历，不限速

    def __init__(self, *, local_path: str | None = DEFAULT_LOCAL_MAILDIR, **kwargs) -> None:  # type: ignore[no-untyped-def]
        super().__init__(**kwargs)
        self.local_path = local_path

    def _iter_eml_files(self) -> Iterator[tuple[str, bytes]]:
        """遍历所有 .eml 文件，yield (relative_path, content)。优先本地，否则下载。"""
        if self.local_path:
            import tarfile
            from pathlib import Path

            p = Path(self.local_path)
            if p.is_file() and p.suffix == ".gz":
                with tarfile.open(p, "r:gz") as tar:
                    for member in tar:
                        if member.isfile() and member.name.endswith("."):
                            f = tar.extractfile(member)
                            if f:
                                yield member.name, f.read()
            elif p.is_dir():
                for f in p.rglob("*"):
                    if f.is_file():
                        yield str(f.relative_to(p)), f.read_bytes()
        else:
            # 下载 tar.gz 到内存并遍历（体积大，建议预下载到本地）
            import tarfile

            logger.info("下载 Enron maildir（~400MB，首次较慢）...")
            with httpx.Client(
                timeout=600.0, headers={"User-Agent": USER_AGENT}, follow_redirects=True
            ) as client:
                resp = client.get(MAILDIR_URL)
                resp.raise_for_status()
            with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:gz") as tar:
                for member in tar:
                    if member.isfile():
                        f = tar.extractfile(member)
                        if f:
                            yield member.name, f.read()

    def fetch(self, resume_from: str | int | None, limit: int | None) -> Iterator[RawDoc]:
        """遍历 maildir 抽样邮件。cursor = 已处理文件路径序号。"""
        yielded = 0
        skip_count = int(resume_from) if resume_from is not None else 0
        seen = 0

        for rel_path, content in self._iter_eml_files():
            if seen < skip_count:
                seen += 1
                continue
            if limit is not None and yielded >= limit:
                break
            yielded += 1
            seen += 1
            yield RawDoc(
                content=content,
                source="enron",
                ext="eml",
                mime="message/rfc822",
                source_uri=f"enron://{rel_path}",
                meta={"cursor": seen, "path": rel_path},
            )


def main() -> int:
    from ingest.connectors.cli_util import run_cli

    return run_cli(
        connector_cls=EnronConnector,
        default_limit=100,
        description="Enron 邮件连接器（100 封抽样）",
    )


if __name__ == "__main__":
    raise SystemExit(main())
