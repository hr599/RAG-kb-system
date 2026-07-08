"""国标/政策文件连接器（v2 §2.1）。

从国家标准全文公开系统（https://openstd.samr.gov.cn）拉取国家标准 PDF/HTML。
另有部委官网（如 gov.cn 政策文件库）可补充。

目标量：100（v2.1）。
cursor：标准编号列表游标。

公开语料铁律：国家标准、政策文件均为公开信息。
国标系统有反爬，建议低频（≤1 req/s）+ 真实 UA。
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import httpx

from ingest.connectors.base import BaseConnector, RawDoc
from ingest.connectors.http_util import USER_AGENT

logger = logging.getLogger(__name__)

SEARCH_URL = "https://openstd.samr.gov.cn/bzgk/gb/std_list"
DETAIL_URL = "https://openstd.samr.gov.cn/bzgk/gb/newGbInfo"
BASE = "https://openstd.samr.gov.cn"


class GovStandardsConnector(BaseConnector):
    source = "govstandards"
    min_request_interval = 1.0  # 国标系统敏感，限速 1 req/s

    def _search_page(self, page_num: int, page_size: int = 15) -> list[dict]:
        """查询一页国标列表。返回 [{hcno, gb_num, name_zh, ...}]。

        国标系统列表页是 HTML 服务端渲染（非 AJAX），hcno 藏在
        onclick="showInfo('XXXX')" 里，紧跟国标编号 GB xxxxx-yyyy。
        """
        params = {
            "p.p1": "1",  # 现行
            "p.p2": "",  # 编号
            "p.p90": "circulationDate",  # 按实施日期
            "p.p91": "desc",
            "pageNumber": page_num,
            "pageSize": page_size,
        }
        headers = {"User-Agent": USER_AGENT, "Referer": f"{BASE}/bzgk/gb/"}
        with httpx.Client(timeout=30.0, headers=headers, follow_redirects=True) as client:
            resp = client.get(SEARCH_URL, params=params)
            resp.raise_for_status()
            return self._parse_list(resp.text)

    def _parse_list(self, html: str) -> list[dict]:
        """从列表页 HTML 提取标准条目。

        模式：onclick="showInfo('HCNO')">GB XXXXX-YYYY</a>
        """
        import re

        # showInfo('32位hex') 后跟 >国标编号<
        pattern = re.compile(r"showInfo\('([A-F0-9]{32})'\)[^>]*>([^<]+)</a>")
        items = []
        for match in pattern.finditer(html):
            items.append({"hcno": match.group(1), "name": match.group(2).strip()})
        return items

    def _download_pdf(self, hcno: str) -> tuple[bytes, str] | None:
        """取某标准的在线预览 PDF。返回 (content, url) 或 None。

        国标 PDF 下载需先访问详情页（newGbInfo?hcno=），从详情页提取真实 PDF 链接。
        部分标准仅提供在线预览（非直接 PDF），此时返回 None 跳过。
        """
        headers = {"User-Agent": USER_AGENT, "Referer": f"{BASE}/bzgk/gb/"}
        try:
            with httpx.Client(timeout=30.0, headers=headers, follow_redirects=True) as client:
                # 1. 详情页
                detail = client.get(DETAIL_URL, params={"hcno": hcno})
                detail.raise_for_status()
                import re

                # 2. 从详情页找 PDF 下载链接（href="...xxx.pdf"）
                pdf_links = re.findall(r'href=["\']([^"\']+\.pdf)["\']', detail.text, re.IGNORECASE)
                if not pdf_links:
                    return None
                pdf_path = pdf_links[0]
                pdf_url = pdf_path if pdf_path.startswith("http") else f"{BASE}{pdf_path}"
                # 3. 下载
                resp = client.get(pdf_url)
                if resp.status_code != 200 or not resp.content.startswith(b"%PDF"):
                    return None
                return resp.content, pdf_url
        except httpx.HTTPError:
            return None

    def fetch(self, resume_from: str | int | None, limit: int | None) -> Iterator[RawDoc]:
        """按页拉取现行国标 PDF。cursor = page_num。"""
        page = int(resume_from) if resume_from is not None else 1
        yielded = 0

        while True:
            if limit is not None and yielded >= limit:
                break
            self.throttle()
            try:
                items = self._search_page(page)
            except httpx.HTTPError as e:
                logger.error("国标查询第 %d 页失败: %s", page, e)
                break

            if not items:
                break

            for item in items:
                if limit is not None and yielded >= limit:
                    break
                result = self._download_pdf(item["hcno"])
                if result is None:
                    continue
                content, url = result
                yielded += 1
                yield RawDoc(
                    content=content,
                    source="govstandards",
                    ext="pdf",
                    mime="application/pdf",
                    source_uri=url,
                    meta={"cursor": page, "hcno": item["hcno"], "name": item["name"]},
                )
            page += 1


def main() -> int:
    from ingest.connectors.cli_util import run_cli

    return run_cli(
        connector_cls=GovStandardsConnector,
        default_limit=100,
        description="国标/政策文件连接器（100）",
    )


if __name__ == "__main__":
    raise SystemExit(main())
