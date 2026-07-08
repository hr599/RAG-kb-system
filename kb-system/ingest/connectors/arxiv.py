"""arXiv 论文连接器（v2 §2.1）。

从 arXiv 拉取论文 PDF（公式/图表极限用例）。
途径：arXiv OAI-PMH 接口取 id 列表 + arxiv.org/pdf/{id} 下载 PDF。
cursor：已处理 arxiv_id 游标（按 id 字典序）。

目标量：100（v2.1）。
arXiv 建议请求间隔 ≥3s（OAI），PDF 下载可略快。

公开语料铁律：arXiv 论文均为公开 arXiv License。
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from collections.abc import Iterator

import httpx

from ingest.connectors.base import BaseConnector, RawDoc
from ingest.connectors.http_util import USER_AGENT

logger = logging.getLogger(__name__)

OAI_URL = (
    "https://oaipmh.arxiv.org/oai"  # 2025 起迁移自此（旧 export.arxiv.org/oai2 301 重定向至此）
)
PDF_URL = "https://arxiv.org/pdf/{arxiv_id}.pdf"
NS_OAI = "http://www.openarchives.org/OAI/2.0/"


class ArxivConnector(BaseConnector):
    source = "arxiv"
    min_request_interval = 3.0  # arXiv OAI 要求 ≥3s

    def __init__(self, *, category: str = "cs", **kwargs) -> None:  # type: ignore[no-untyped-def]
        super().__init__(**kwargs)
        self.category = category

    def _list_ids(self, token: str | None = None) -> tuple[list[str], str | None]:
        """OAI ListRecords 取 arxiv_id 列表与 resumptionToken。

        用 set 过滤分类（如 cs.AI）。返回 (ids, next_token)。
        """
        params: dict[str, str] = {
            "verb": "ListRecords",
            "metadataPrefix": "oai_dc",
            "set": self.category,
        }
        if token:
            params = {"verb": "ListRecords", "resumptionToken": token}

        with httpx.Client(
            timeout=60.0, headers={"User-Agent": USER_AGENT}, follow_redirects=True
        ) as client:
            resp = client.get(OAI_URL, params=params)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)

        ids: list[str] = []
        for record in root.findall(f".//{{{NS_OAI}}}record"):
            # arXiv OAI identifier 形如 oai:arXiv.org:1234.5678
            identifier = record.findtext(f".//{{{NS_OAI}}}identifier")
            if identifier and "arXiv.org:" in identifier:
                arxiv_id = identifier.split("arXiv.org:", 1)[1]
                ids.append(arxiv_id)

        token_el = root.find(f".//{{{NS_OAI}}}resumptionToken")
        next_token = token_el.text if token_el is not None and token_el.text else None
        return ids, next_token

    def fetch(self, resume_from: str | int | None, limit: int | None) -> Iterator[RawDoc]:
        """遍历分类论文，下载 PDF。cursor = 上次最后处理的 arxiv_id。"""
        token = None
        yielded = 0
        skip_until = str(resume_from) if resume_from is not None else None

        while True:
            if limit is not None and yielded >= limit:
                break
            self.throttle()
            try:
                ids, token = self._list_ids(token)
            except httpx.HTTPError as e:
                logger.error("arXiv OAI 查询失败: %s", e)
                break

            if not ids:
                break

            for arxiv_id in ids:
                if limit is not None and yielded >= limit:
                    break
                # 断点续传：跳过 cursor 之前的
                if skip_until and arxiv_id < skip_until:
                    continue

                self.throttle()
                url = PDF_URL.format(arxiv_id=arxiv_id)
                try:
                    with httpx.Client(
                        timeout=60.0, headers={"User-Agent": USER_AGENT}, follow_redirects=True
                    ) as client:
                        resp = client.get(url)
                        resp.raise_for_status()
                        content = resp.content
                except httpx.HTTPError as e:
                    logger.warning("下载 %s 失败: %s", url, e)
                    continue

                yielded += 1
                yield RawDoc(
                    content=content,
                    source="arxiv",
                    ext="pdf",
                    mime="application/pdf",
                    source_uri=url,
                    meta={"cursor": arxiv_id, "arxiv_id": arxiv_id, "category": self.category},
                )

            if not token:
                break


def main() -> int:
    from ingest.connectors.cli_util import run_cli

    return run_cli(
        connector_cls=ArxivConnector, default_limit=100, description="arXiv 论文连接器（100）"
    )


if __name__ == "__main__":
    raise SystemExit(main())
