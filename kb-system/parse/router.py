"""解析路由判定(v2 §3.1,设计文档 §4.1)。

入口处按类型和文本层检测分流,是吞吐的关键:
    PDF 有文本层 → fast path(CPU, PyMuPDF)
    PDF 扫描/复杂版面 → VLM path(GPU, MinerU)
    docx/pptx/xlsx → native path(CPU)
    eml/msg → mail path(CPU)
    txt/md/code → direct(CPU)

纯函数,不依赖外部服务(除 PDF 文本层检测按需懒导入 PyMuPDF)。
"""

from __future__ import annotations

import logging
from enum import StrEnum

logger = logging.getLogger(__name__)

# ── 路由枚举 ────────────────────────────────────────────────────────


class ParseRoute(StrEnum):
    """5 条解析路径。CPU 路径(fast/native/mail/direct)本轮占位,VLM 本轮落地。"""

    FAST = "fast"  # PDF 有文本层(CPU, PyMuPDF)
    VLM = "vlm"  # 扫描/复杂版面/图片(GPU, MinerU)
    NATIVE = "native"  # docx/pptx/xlsx(CPU)
    MAIL = "mail"  # eml/msg(CPU)
    DIRECT = "direct"  # txt/md/code(CPU)


# ── ext → 路由的静态映射(无歧义类型)──────────────────────────────
# PDF 单独走文本层检测(fast vs VLM),不在此表
_EXT_TO_ROUTE: dict[str, ParseRoute] = {}

# docx/pptx/xlsx → native
for _e in ("docx", "pptx", "xlsx"):
    _EXT_TO_ROUTE[_e] = ParseRoute.NATIVE

# 邮件 → mail
for _e in ("eml", "msg"):
    _EXT_TO_ROUTE[_e] = ParseRoute.MAIL

# 图片 → VLM(MinerU OCR)
for _e in ("png", "jpg", "jpeg"):
    _EXT_TO_ROUTE[_e] = ParseRoute.VLM

# 代码/纯文本/markdown → direct
for _e in (
    "md",
    "markdown",
    "rst",
    "txt",
    "py",
    "ts",
    "js",
    "java",
    "go",
    "c",
    "cpp",
    "h",
    "json",
    "yaml",
    "yml",
    "toml",
    "ini",
    "cfg",
    "sh",
    "html",
    "htm",
):
    _EXT_TO_ROUTE[_e] = ParseRoute.DIRECT


# ── PDF 文本层检测阈值(设计文档 §4.1:可提取字符占比 >70%)─────────
PDF_TEXT_RATIO_THRESHOLD = 0.7


# 每页平均可提取字符数 ≥此值 → 判为有文本层(fast path)。
# 扫描件 OCR 前文本层为空(0-10 字符/页),数字原生 PDF 通常 >100。
# 50 是保守阈值:低于此值大概率是扫描件/图片为主。
PDF_CHARS_PER_PAGE_THRESHOLD = 50


def detect_pdf_text_ratio(content: bytes, sample_pages: int = 5) -> float:
    """检测 PDF 文本层可提取性(v2 §3.1 / 设计文档 §4.1)。

    返回抽样页的「平均每页可提取字符数 / 阈值」(0.0-1.0+),≥1.0 → 有文本层。
    用每页字符数而非面积密度:扫描件 OCR 前 ~0 字符/页,数字原生 PDF >100/页,
    区分度高且不受页面尺寸影响。

    懒导入 PyMuPDF:未安装时回退保守判定(返回 0.0 → 走 VLM,更安全)。
    """
    try:
        import fitz  # PyMuPDF,懒导入
    except ImportError:
        logger.debug("PyMuPDF 未安装,PDF 文本层检测回退 → 视为扫描件(走 VLM)")
        return 0.0

    try:
        doc = fitz.open(stream=content, filetype="pdf")
    except Exception:  # noqa: BLE001 - 损坏/加密 PDF 打不开,交给失败处理
        logger.debug("PDF 无法打开(fitz.open 失败),文本层检测返回 0.0")
        return 0.0

    if doc.page_count == 0:
        doc.close()
        return 0.0

    char_counts = []
    n = min(sample_pages, doc.page_count)
    for i in range(n):
        page = doc.load_page(i)
        text = page.get_text("text").strip()
        char_counts.append(len(text))
    doc.close()

    avg_chars = sum(char_counts) / len(char_counts) if char_counts else 0.0
    # 归一化到 [0, 1+]:avg_chars / threshold。>1.0 表示超过阈值,有文本层。
    return avg_chars / PDF_CHARS_PER_PAGE_THRESHOLD


def is_text_layer_pdf(content: bytes, threshold: float = PDF_TEXT_RATIO_THRESHOLD) -> bool:
    """判定 PDF 是否有可用文本层(→ fast path)。"""
    return detect_pdf_text_ratio(content) >= threshold


def route_document(
    *,
    ext: str,
    mime: str | None = None,
    content_sample: bytes | None = None,
    source: str | None = None,
) -> ParseRoute:
    """解析路由判定(设计文档 §4.1 路由表的代码化)。

    Args:
        ext: 文件扩展名(不含点号,如 "pdf" / "docx" / "md")。
        mime: MIME 类型(辅助判定,可选)。
        content_sample: 原始字节样本(PDF 判定文本层需要;其他类型可空)。
        source: 文档来源标识(如 cninfo/arxiv)。部分来源需强制路由:
            arxiv 论文含公式,fast path 会丢失 LaTeX,强制走 VLM。

    Returns:
        ParseRoute 枚举值。

    路由逻辑:
        - PDF:有文本层(字符占比 >70%)→ fast;否则 → vlm
        - 但 arxiv 来源强制 VLM(公式识别需要 MinerU)
        - docx/pptx/xlsx → native
        - eml/msg → mail
        - 图片(png/jpg)→ vlm
        - 文本/代码/标记 → direct
        - 未知 ext:mime 兜底,仍未知 → direct(原文透传最安全)
    """
    ext_norm = ext.lower().lstrip(".")

    # 来源强制路由:arxiv 论文公式密集,fast path 会丢失 LaTeX,强制 VLM
    if source == "arxiv":
        return ParseRoute.VLM

    # PDF 单独走文本层检测
    if ext_norm == "pdf" or (mime and "pdf" in mime):
        if content_sample is None:
            # 无样本无法检测文本层,保守走 VLM(确保能解析)
            logger.debug("PDF 无 content_sample,保守路由到 VLM")
            return ParseRoute.VLM
        return ParseRoute.FAST if is_text_layer_pdf(content_sample) else ParseRoute.VLM

    # 静态映射
    route = _EXT_TO_ROUTE.get(ext_norm)
    if route is not None:
        return route

    # mime 兜底
    if mime:
        mime_lower = mime.lower()
        if "officedocument" in mime_lower or "msword" in mime_lower:
            return ParseRoute.NATIVE
        if "message/rfc822" in mime_lower or "email" in mime_lower:
            return ParseRoute.MAIL
        if mime_lower.startswith("text/"):
            return ParseRoute.DIRECT
        if "image/" in mime_lower:
            return ParseRoute.VLM

    # 未知类型:direct 最安全(原文透传不丢信息)
    logger.debug("未知 ext=%s mime=%s,路由到 direct(原文透传)", ext, mime)
    return ParseRoute.DIRECT


__all__ = [
    "PDF_TEXT_RATIO_THRESHOLD",
    "ParseRoute",
    "detect_pdf_text_ratio",
    "is_text_layer_pdf",
    "route_document",
]
