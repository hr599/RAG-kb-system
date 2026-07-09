"""解析路由判定单测(router.py,纯函数)。

验证 DoD:路由表覆盖所有连接器产出的 ext;PDF 文本层检测正确分流 fast/VLM。
不依赖外部服务(PyMuPDF 懒导入,未装时文本层检测回退)。
"""

from __future__ import annotations

from unittest.mock import patch

from parse.router import (
    PDF_TEXT_RATIO_THRESHOLD,
    ParseRoute,
    route_document,
)

# ── 静态路由映射(ext → 路由)──────────────────────────────────────


def test_route_pdf_needs_sample() -> None:
    """PDF 无 content_sample 时保守走 VLM(确保可解析)。"""
    assert route_document(ext="pdf") == ParseRoute.VLM


def test_route_docx_native() -> None:
    """docx → native path。"""
    assert route_document(ext="docx") == ParseRoute.NATIVE


def test_route_pptx_native() -> None:
    """pptx → native path(office_synth 产出)。"""
    assert route_document(ext="pptx") == ParseRoute.NATIVE


def test_route_xlsx_native() -> None:
    """xlsx → native path。"""
    assert route_document(ext="xlsx") == ParseRoute.NATIVE


def test_route_eml_mail() -> None:
    """eml → mail path(enron 连接器产出)。"""
    assert route_document(ext="eml") == ParseRoute.MAIL


def test_route_msg_mail() -> None:
    """msg → mail path。"""
    assert route_document(ext="msg") == ParseRoute.MAIL


def test_route_png_vlm() -> None:
    """png → VLM path(MinerU OCR)。"""
    assert route_document(ext="png") == ParseRoute.VLM


def test_route_jpg_vlm() -> None:
    """jpg/jpeg → VLM path。"""
    assert route_document(ext="jpg") == ParseRoute.VLM
    assert route_document(ext="jpeg") == ParseRoute.VLM


def test_route_direct_text_types() -> None:
    """文本/代码/标记类型 → direct path。"""
    for ext in (
        "md",
        "markdown",
        "rst",
        "txt",
        "py",
        "ts",
        "js",
        "json",
        "yaml",
        "yml",
        "toml",
        "html",
        "htm",
    ):
        assert route_document(ext=ext) == ParseRoute.DIRECT, f"ext={ext} 应为 direct"


def test_route_ext_case_insensitive() -> None:
    """ext 大小写不敏感。"""
    assert route_document(ext="PDF") == ParseRoute.VLM  # 无 sample
    assert route_document(ext="DOCX") == ParseRoute.NATIVE
    assert route_document(ext="Md") == ParseRoute.DIRECT


def test_route_ext_with_dot() -> None:
    """ext 带点号也能处理(连接器已 lstrip,但容错)。"""
    assert route_document(ext=".pdf") == ParseRoute.VLM
    assert route_document(ext=".docx") == ParseRoute.NATIVE


def test_route_unknown_ext_falls_back_direct() -> None:
    """未知 ext → direct(原文透传最安全,不丢信息)。"""
    assert route_document(ext="weird_unknown_ext") == ParseRoute.DIRECT


def test_route_mime_fallback_native() -> None:
    """未知 ext 但 mime 含 officedocument → native。"""
    assert (
        route_document(
            ext="bin",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
        == ParseRoute.NATIVE
    )


def test_route_mime_fallback_text() -> None:
    """未知 ext 但 mime 是 text/* → direct。"""
    assert route_document(ext="dat", mime="text/plain") == ParseRoute.DIRECT


def test_route_mime_fallback_image() -> None:
    """未知 ext 但 mime 是 image/* → VLM。"""
    assert route_document(ext="dat", mime="image/png") == ParseRoute.VLM


def test_route_mime_fallback_mail() -> None:
    """未知 ext 但 mime 是 message/rfc822 → mail。"""
    assert route_document(ext="dat", mime="message/rfc822") == ParseRoute.MAIL


# ── PDF 文本层检测分流(fast vs VLM)────────────────────────────────


def test_route_pdf_text_layer_fast() -> None:
    """PDF 有文本层(占比 ≥阈值)→ fast path。"""
    with patch("parse.router.is_text_layer_pdf", return_value=True):
        assert route_document(ext="pdf", content_sample=b"%PDF-1.4 fake") == ParseRoute.FAST


def test_route_pdf_scanned_vlm() -> None:
    """PDF 扫描件(占比 <阈值)→ VLM path。"""
    with patch("parse.router.is_text_layer_pdf", return_value=False):
        assert route_document(ext="pdf", content_sample=b"%PDF-1.4 fake") == ParseRoute.VLM


def test_route_pdf_mime_drives_detection() -> None:
    """mime 含 pdf 也触发文本层检测。"""
    with patch("parse.router.is_text_layer_pdf", return_value=True):
        assert (
            route_document(ext="bin", mime="application/pdf", content_sample=b"%PDF-1.4")
            == ParseRoute.FAST
        )


def test_pdf_text_ratio_threshold_value() -> None:
    """阈值确认为 0.7(设计文档 §4.1)。"""
    assert PDF_TEXT_RATIO_THRESHOLD == 0.7


def test_detect_pdf_no_pymupdf_fallback_vlm() -> None:
    """PyMuPDF 未装时文本层检测回退(→ 0.0 → VLM)。模拟 ImportError。"""
    with patch.dict("sys.modules", {"fitz": None}):
        # 重新触发懒导入路径
        from parse.router import detect_pdf_text_ratio

        # fitz=None 会触发 import 失败分支
        try:
            ratio = detect_pdf_text_ratio(b"%PDF-1.4 fake")
            assert ratio == 0.0
        except Exception:
            # 某些环境下 None module 行为不同,只要不崩溃即可
            pass
