"""LLM 合成 Office 文档连接器（v2 §2.1）。

用 LiteLLM chat-cheap 生成虚构企业模板内容（会议纪要/周报/制度），
经 python-docx / python-pptx 渲染为原生 Office 格式（docx/pptx）。
覆盖 Office 模态（M2 native path 测试用）。

目标量：100（v2.1）。
cursor：seed 游标（确定性：相同 seed 生成相同内容，保证可复现）。

公开语料铁律：生成虚构内容（虚构公司名 ACME-KB / 项目代号 KB-*），绝无真实企业数据。
依赖：LiteLLM chat-cheap 可用；python-docx / python-pptx（需 pip install）。
"""

from __future__ import annotations

import io
import logging
import random
from collections.abc import Iterator

import httpx

from ingest.config import Settings
from ingest.connectors.base import BaseConnector, RawDoc

logger = logging.getLogger(__name__)

# 模板类型配比
DOC_TYPES = ["meeting_minutes", "weekly_report", "policy", "project_proposal"]
DOC_TYPE_LABELS = {
    "meeting_minutes": "会议纪要",
    "weekly_report": "部门周报",
    "policy": "管理制度",
    "project_proposal": "项目立项书",
}

PROMPT_TEMPLATE = """请生成一份**虚构企业**的{label}，用于知识管理系统的测试语料。
要求：
- 公司名固定为「ACME-KB 科技有限公司」，项目代号用 KB-{seed:04d}
- 内容真实合理但纯属虚构，不涉及任何真实企业/人物
- 中文，约 300-500 字
- 包含 1-2 个简单表格（用 markdown 表格语法）

直接输出正文，不要任何解释。"""


class OfficeSynthConnector(BaseConnector):
    source = "office_synth"
    min_request_interval = 0.5  # LLM 调用限速

    def __init__(
        self,
        *,
        format: str = "docx",  # docx | pptx
        settings: Settings | None = None,
    ) -> None:
        super().__init__(settings=settings)
        self.format = format

    def _generate_markdown(self, seed: int) -> str:
        """调 LiteLLM chat-cheap 生成 markdown 内容。"""
        rng = random.Random(seed)
        doc_type = rng.choice(DOC_TYPES)
        label = DOC_TYPE_LABELS[doc_type]
        prompt = PROMPT_TEMPLATE.format(label=label, seed=seed)

        payload = {
            "model": "chat-cheap",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1024,  # DeepSeek 系列需较大 max_tokens
        }
        base = self.settings.litellm_base_url
        headers = {"Authorization": f"Bearer {self.settings.litellm_master_key}"}
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(f"{base}/v1/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"]

    def _markdown_to_docx(self, md: str) -> bytes:
        """简单把 markdown 转成 docx（标题 + 段落 + 表格）。"""
        from docx import Document

        doc = Document()
        for line in md.splitlines():
            line = line.rstrip()
            if not line:
                continue
            if line.startswith("# "):
                doc.add_heading(line[2:], level=1)
            elif line.startswith("## "):
                doc.add_heading(line[3:], level=2)
            elif line.startswith("|"):
                # 表格行：跳过分隔行，简单处理
                if "---" in line:
                    continue
                cells = [c.strip() for c in line.strip("|").split("|")]
                if not doc.tables or not _last_table_empty(doc.tables[-1], cells):
                    table = doc.add_table(rows=1, cols=len(cells))
                    table.style = "Light Grid Accent 1"
                else:
                    table = doc.tables[-1]
                    table.add_row()
                for i, cell_text in enumerate(cells):
                    if i < len(table.rows[-1].cells):
                        table.rows[-1].cells[i].text = cell_text
            else:
                doc.add_paragraph(line)
        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue()

    def _markdown_to_pptx(self, md: str) -> bytes:
        """简单把 markdown 转成 pptx（每个 ## 一个 slide）。"""
        from pptx import Presentation

        prs = Presentation()
        slides_content: list[tuple[str, list[str]]] = []
        current_title = "概述"
        current_body: list[str] = []

        for line in md.splitlines():
            line = line.rstrip()
            if line.startswith("# ") and not slides_content:
                current_title = line[2:]
            elif line.startswith("## "):
                slides_content.append((current_title, current_body))
                current_title = line[3:]
                current_body = []
            elif line and not line.startswith("|") and "---" not in line:
                current_body.append(line)
        slides_content.append((current_title, current_body))

        for title, body in slides_content:
            slide = prs.slides.add_slide(prs.slide_layouts[1])
            slide.shapes.title.text = title
            slide.placeholders[1].text = "\n".join(body[:6]) if body else "（无内容）"
        buf = io.BytesIO()
        prs.save(buf)
        return buf.getvalue()

    def _render(self, md: str) -> bytes:
        if self.format == "pptx":
            return self._markdown_to_pptx(md)
        return self._markdown_to_docx(md)

    def fetch(self, resume_from: str | int | None, limit: int | None) -> Iterator[RawDoc]:
        """按 seed 生成文档。cursor = seed。"""
        start_seed = int(resume_from) if resume_from is not None else 0
        count = 0

        while True:
            if limit is not None and count >= limit:
                break
            seed = start_seed + count
            self.throttle()
            try:
                md = self._generate_markdown(seed)
                content = self._render(md)
            except httpx.HTTPError as e:
                logger.error("生成 seed=%d 失败（chat-cheap 是否可用？）: %s", seed, e)
                break
            except ImportError as e:
                logger.error(
                    "缺少 python-docx/python-pptx: %s（pip install python-docx python-pptx）", e
                )
                break

            count += 1
            mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            if self.format == "pptx":
                mime = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
            yield RawDoc(
                content=content,
                source="office_synth",
                ext=self.format,
                mime=mime,
                source_uri=f"office_synth://seed/{seed}",
                meta={"cursor": seed + 1, "seed": seed, "format": self.format},
            )


def _last_table_empty(table, cells: list[str]) -> bool:
    """判断表格最后一行是否为空（可复用）。"""
    if not table.rows:
        return True
    return all(not c.text for c in table.rows[-1].cells)


def main() -> int:
    from ingest.connectors.cli_util import run_cli

    return run_cli(
        connector_cls=OfficeSynthConnector,
        default_limit=100,
        description="LLM 合成 Office 连接器（100）",
    )


if __name__ == "__main__":
    raise SystemExit(main())
