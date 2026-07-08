"""巨潮资讯网连接器（v2 §2.1）。

从 cninfo 公告查询接口拉取 A 股年报/公告 PDF。
接口：POST http://www.cninfo.com.cn/new/hisAnnouncement/query（公开 JSON API）
cursor：pageNum（分页页码），断点续传按页推进。

目标量：400 PDF（v2.1 规模调整）。
限速：≤2 req/s（接口要求），通过基类 throttle 控制。

注意：该接口为非正式对外公开 API，请求需带 User-Agent/Referer，避免被封。
公开语料铁律（§2.1）：年报/公告均为公开披露信息，符合开发期数据要求。
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import httpx

from ingest.connectors.base import BaseConnector, RawDoc
from ingest.connectors.http_util import USER_AGENT

logger = logging.getLogger(__name__)

QUERY_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
PAGE_SIZE = 30  # 每页公告数（接口上限）
# category=category_ndbg_szsh：年报；可选 ndbg_szsh(年报)/sjbg_szsh(季报)/bndbg_szsh(半年报)
DEFAULT_CATEGORY = "category_ndbg_szsh"


class CninfoConnector(BaseConnector):
    source = "cninfo"
    min_request_interval = 0.55  # 限速 ≤2 req/s，留余量

    def __init__(self, *, category: str = DEFAULT_CATEGORY, **kwargs) -> None:  # type: ignore[no-untyped-def]
        super().__init__(**kwargs)
        self.category = category

    def _query_page(self, page_num: int) -> dict:
        """查询单页公告列表。返回 JSON（含 announcements 列表）。"""
        data = {
            "pageNum": page_num,
            "pageSize": PAGE_SIZE,
            "column": "szse",  # 深市（也可改 sse 上交所）
            "tabName": "fulltext",
            "category": self.category,
            "seDate": "2024-01-01~2025-12-31",  # 近两年年报
            "isHLtitle": "true",
        }
        headers = {
            "User-Agent": USER_AGENT,
            "Referer": "http://www.cninfo.com.cn/new/commonUrl/pageOfSearch",
            "X-Requested-With": "XMLHttpRequest",
            "Content-Type": "application/x-www-form-urlencoded",
        }
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(QUERY_URL, data=data, headers=headers)
            resp.raise_for_status()
            return resp.json()

    def fetch(self, resume_from: str | int | None, limit: int | None) -> Iterator[RawDoc]:
        """按页拉取年报 PDF。cursor = page_num。"""
        page = int(resume_from) if resume_from is not None else 1
        yielded = 0

        while True:
            if limit is not None and yielded >= limit:
                break

            self.throttle()
            try:
                result = self._query_page(page)
            except httpx.HTTPError as e:
                logger.error("cninfo 查询第 %d 页失败: %s", page, e)
                break

            announcements = result.get("announcements") or []
            if not announcements:
                logger.info("cninfo 第 %d 页无公告，结束", page)
                break

            for ann in announcements:
                if limit is not None and yielded >= limit:
                    break
                adjunct_url = ann.get("adjunctUrl")
                title = ann.get("announcementTitle", "").strip()
                if not adjunct_url:
                    continue
                pdf_url = f"http://static.cninfo.com.cn/{adjunct_url}"
                self.throttle()
                try:
                    content = self._download_pdf(pdf_url)
                except httpx.HTTPError as e:
                    logger.warning("下载失败 %s: %s", pdf_url, e)
                    continue

                yielded += 1
                yield RawDoc(
                    content=content,
                    source="cninfo",
                    ext="pdf",
                    mime="application/pdf",
                    source_uri=pdf_url,
                    meta={"cursor": page, "title": title, "sec_code": ann.get("secCode")},
                )

            # 页内循环结束后，若已达 limit 则停止翻页（外层 while 退出）
            if limit is not None and yielded >= limit:
                break
            page += 1

    def _download_pdf(self, url: str) -> bytes:
        from ingest.connectors.http_util import http_get_bytes

        return http_get_bytes(url)


def main() -> int:
    from ingest.connectors.cli_util import run_cli

    return run_cli(
        connector_cls=CninfoConnector,
        default_limit=400,
        description="巨潮资讯年报连接器（400 PDF）",
    )


if __name__ == "__main__":
    raise SystemExit(main())
