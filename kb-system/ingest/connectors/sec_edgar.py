"""SEC EDGAR 连接器（v2 §2.1）。

从 SEC EDGAR 拉取 10-K / 10-Q 财报。
途径：EDGAR full-text search API（https://efts.sec.gov/LATEST/search-index?q=...）
     + submissions API（https://data.sec.gov/submissions/CIK...json）
cursor：已处理 filing 的序号（按 submissions 列表游标推进）。

目标量：150（v2.1）。
SEC 强制要求 User-Agent 含联系方式，否则封 IP。

公开语料铁律：SEC 财报为公开披露信息。
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import httpx

from ingest.connectors.base import BaseConnector, RawDoc
from ingest.connectors.http_util import USER_AGENT

logger = logging.getLogger(__name__)

# 一组高 CIK 的上市公司（按字母序），用于遍历拉取最新 10-K
# 完整列表可从 https://www.sec.gov/files/company_tickers.json 获取
SAMPLE_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik_padded}.json"
EDGAR_HOST = "https://www.sec.gov"

# SEC 要求 User-Agent 含邮箱；此处用项目仓库作身份标识
SEC_UA = f"{USER_AGENT} research@example.com"


class SecEdgarConnector(BaseConnector):
    source = "sec_edgar"
    min_request_interval = 0.15  # SEC 限速 10 req/s，留余量

    def __init__(self, *, forms: tuple[str, ...] = ("10-K", "10-Q"), **kwargs) -> None:  # type: ignore[no-untyped-def]
        super().__init__(**kwargs)
        self.forms = forms
        self._tickers: list[dict] | None = None

    def _load_tickers(self) -> list[dict]:
        """加载公司列表（CIK + ticker + title）。"""
        if self._tickers is not None:
            return self._tickers
        with httpx.Client(timeout=30.0, headers={"User-Agent": SEC_UA}) as client:
            resp = client.get(SAMPLE_TICKERS_URL)
            resp.raise_for_status()
            data = resp.json()
        # JSON 结构：{"0": {"cik_str":..., "ticker":..., "title":...}, ...}
        self._tickers = list(data.values())
        return self._tickers

    def _get_recent_filings(self, cik: int) -> list[dict]:
        """取某 CIK 最近符合 form 类型的 filing。"""
        cik_padded = str(cik).zfill(10)
        url = SUBMISSIONS_URL.format(cik_padded=cik_padded)
        with httpx.Client(timeout=30.0, headers={"User-Agent": SEC_UA}) as client:
            resp = client.get(url)
            resp.raise_for_status()
            data = resp.json()
        recent = data.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        accnos = recent.get("accessionNumber", [])
        primary_docs = recent.get("primaryDocument", [])
        result = []
        for i, form in enumerate(forms):
            if form in self.forms:
                acc = accnos[i].replace("-", "")
                result.append(
                    {
                        "form": form,
                        "date": dates[i],
                        "url": f"{EDGAR_HOST}/Archives/edgar/data/{cik}/{acc}/{primary_docs[i]}",
                    }
                )
        return result

    def fetch(self, resume_from: str | int | None, limit: int | None) -> Iterator[RawDoc]:
        """遍历公司，每家取最新 1-2 份 10-K/10-Q。cursor = 已处理公司序号。"""
        start_idx = int(resume_from) if resume_from is not None else 0
        tickers = self._load_tickers()
        yielded = 0

        for idx in range(start_idx, len(tickers)):
            if limit is not None and yielded >= limit:
                break
            self.throttle()
            t = tickers[idx]
            cik = t["cik_str"]
            try:
                filings = self._get_recent_filings(cik)
            except httpx.HTTPError as e:
                logger.warning("取 %s (CIK=%d) filing 失败: %s", t.get("ticker"), cik, e)
                continue

            for f in filings[:2]:  # 每家公司最多取 2 份
                if limit is not None and yielded >= limit:
                    break
                self.throttle()
                try:
                    content = self._download(f["url"])
                except httpx.HTTPError as e:
                    logger.warning("下载失败 %s: %s", f["url"], e)
                    continue
                yielded += 1
                yield RawDoc(
                    content=content,
                    source="sec_edgar",
                    ext="htm",
                    mime="text/html",
                    source_uri=f["url"],
                    meta={
                        "cursor": idx + 1,
                        "form": f["form"],
                        "cik": cik,
                        "ticker": t.get("ticker"),
                    },
                )

    def _download(self, url: str) -> bytes:
        with httpx.Client(timeout=30.0, headers={"User-Agent": SEC_UA}) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return resp.content


def main() -> int:
    from ingest.connectors.cli_util import run_cli

    return run_cli(
        connector_cls=SecEdgarConnector,
        default_limit=150,
        description="SEC EDGAR 财报连接器（150）",
    )


if __name__ == "__main__":
    raise SystemExit(main())
