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


def detect_pdf_text_ratio(content: bytes, sample_pages: int = 5) -> float:
    """检测 PDF 文本层可提取字符占比(v2 §3.1 / 设计文档 §4.1)。

    抽样前 sample_pages 页,计算「PyMuPDF 可提取字符」相对「页面面积启发」的占比。
    >70% → 有文本层(fast path);否则 → 扫描/复杂版面(VLM path)。

    懒导入 PyMuPDF:未安装时回退保守判定(返回 0.0 → 走 VLM,更安全)。
    占比估算:用每页可提取文本长度 / max(页面积/100, 1) 的均值。这是启发式,
    旨在区分"纯文本层 PDF"与"扫描件/图像为主 PDF",不追求精确。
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

    ratios = []
    n = min(sample_pages, doc.page_count)
    for i in range(n):
        page = doc.load_page(i)
        text = page.get_text("text").strip()
        rect = page.rect
        # 启发式:每 100 平方单位约 1 个字符为"中等密度文本页"
        area_norm = max(rect.width * rect.height / 100, 1.0)
        # 文本密度:可提取字符数 / 面积归一化。clamp 到 [0, 1]
        density = min(len(text) / area_norm, 1.0) if text else 0.0
        ratios.append(density)
    doc.close()

    return sum(ratios) / len(ratios) if ratios else 0.0


def is_text_layer_pdf(content: bytes, threshold: float = PDF_TEXT_RATIO_THRESHOLD) -> bool:
    """判定 PDF 是否有可用文本层(→ fast path)。"""
    return detect_pdf_text_ratio(content) >= threshold


def route_document(
    *,
    ext: str,
    mime: str | None = None,
    content_sample: bytes | None = None,
) -> ParseRoute:
    """解析路由判定(设计文档 §4.1 路由表的代码化)。

    Args:
        ext: 文件扩展名(不含点号,如 "pdf" / "docx" / "md")。
        mime: MIME 类型(辅助判定,可选)。
        content_sample: 原始字节样本(PDF 判定文本层需要;其他类型可空)。

    Returns:
        ParseRoute 枚举值。

    路由逻辑:
        - PDF:有文本层(字符占比 >70%)→ fast;否则 → vlm
        - docx/pptx/xlsx → native
        - eml/msg → mail
        - 图片(png/jpg)→ vlm
        - 文本/代码/标记 → direct
        - 未知 ext:mime 兜底,仍未知 → direct(原文透传最安全)
    """
    ext_norm = ext.lower().lstrip(".")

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
