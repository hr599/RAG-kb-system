"""VLM 解析器单测(vlm.py 的可测部分)。

SSH/SCP 子操作不测(需云机);测产出解析(_build_output)和错误分类(_classify_error)
这两个纯逻辑。用临时目录构造 MinerU 产出结构验证解析。
"""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from parse.parsers import ParsedOutput
from parse.parsers.vlm import VlmParser


def _make_parser() -> VlmParser:
    return VlmParser(ssh_host="fake", remote_workdir="/tmp/test")


# ── _build_output:MinerU 产出目录 → ParsedOutput ──────────────────


def test_build_output_parses_markdown(tmp_path: Path) -> None:
    """正确解析 MinerU 产出的 .md 文件为 content_md。"""
    out_dir = tmp_path / "out_doc"
    out_dir.mkdir()
    (out_dir / "doc.md").write_text("# 标题\n解析正文", encoding="utf-8")

    parser = _make_parser()
    output = parser._build_output(out_dir, uuid4(), "")

    assert isinstance(output, ParsedOutput)
    assert output.content_md == "# 标题\n解析正文"


def test_build_output_parses_content_list_json(tmp_path: Path) -> None:
    """正确解析 content_list.json 为 blocks。"""
    out_dir = tmp_path / "out_doc"
    out_dir.mkdir()
    (out_dir / "doc.md").write_text("正文", encoding="utf-8")
    blocks_list = [{"type": "text", "page_idx": 0, "bbox": [0, 0, 100, 50]}]
    (out_dir / "doc_content_list.json").write_text(
        json.dumps(blocks_list, ensure_ascii=False), encoding="utf-8"
    )

    parser = _make_parser()
    output = parser._build_output(out_dir, uuid4(), "")

    # list 被包装成 {"blocks": [...]}
    assert output.blocks == {"blocks": blocks_list}


def test_build_output_collects_images(tmp_path: Path) -> None:
    """正确收集 images/ 目录下的图片为 assets。"""
    out_dir = tmp_path / "out_doc"
    out_dir.mkdir()
    (out_dir / "doc.md").write_text("正文", encoding="utf-8")
    img_dir = out_dir / "images"
    img_dir.mkdir()
    (img_dir / "table1.png").write_bytes(b"\x89PNG fake table")
    (img_dir / "fig2.jpg").write_bytes(b"\xff\xd8 fake figure")

    parser = _make_parser()
    output = parser._build_output(out_dir, uuid4(), "")

    assert "table1.png" in output.assets
    assert "fig2.jpg" in output.assets
    assert output.assets["table1.png"] == b"\x89PNG fake table"


def test_build_output_missing_dir_raises(tmp_path: Path) -> None:
    """产出目录不存在 → ParseError(corrupted)。"""
    from parse.parsers import ParseError

    parser = _make_parser()
    try:
        parser._build_output(tmp_path / "nonexistent", uuid4(), "")
        raise AssertionError("应抛 ParseError")
    except ParseError as e:
        assert e.error_class == "corrupted"


def test_build_output_no_markdown_raises(tmp_path: Path) -> None:
    """产出目录存在但无 .md → ParseError(corrupted)。"""
    from parse.parsers import ParseError

    out_dir = tmp_path / "out_doc"
    out_dir.mkdir()
    # 只有 json 没有 md
    (out_dir / "doc_content_list.json").write_text("[]", encoding="utf-8")

    parser = _make_parser()
    try:
        parser._build_output(out_dir, uuid4(), "")
        raise AssertionError("应抛 ParseError")
    except ParseError as e:
        assert e.error_class == "corrupted"


def test_build_output_malformed_json_keeps_empty(tmp_path: Path) -> None:
    """content_list.json 损坏 → blocks 留空,不崩溃。"""
    out_dir = tmp_path / "out_doc"
    out_dir.mkdir()
    (out_dir / "doc.md").write_text("正文", encoding="utf-8")
    (out_dir / "doc_content_list.json").write_text("{bad json", encoding="utf-8")

    parser = _make_parser()
    output = parser._build_output(out_dir, uuid4(), "")

    assert output.blocks == {}  # 留空,不崩溃


# ── _classify_error:错误分类映射 ──────────────────────────────────


def test_classify_encrypted() -> None:
    """加密 PDF → encrypted_pdf。"""
    parser = _make_parser()
    assert parser._classify_error("File is encrypted, password required") == "encrypted_pdf"
    assert parser._classify_error("文件加密,需要权限") == "encrypted_pdf"


def test_classify_corrupted() -> None:
    """损坏文件 → corrupted。"""
    parser = _make_parser()
    assert parser._classify_error("not a valid PDF file") == "corrupted"
    assert parser._classify_error("cannot open document") == "corrupted"


def test_classify_oversized() -> None:
    """OOM/过大 → oversized。"""
    parser = _make_parser()
    assert parser._classify_error("CUDA out of memory") == "oversized"
    assert parser._classify_error("file too large to process") == "oversized"


def test_classify_unknown() -> None:
    """无法识别的错误 → unknown。"""
    parser = _make_parser()
    assert parser._classify_error("some random error") == "unknown"


# ── _scp_pull:tar 打包传输模式 ────────────────────────────────────


def test_scp_pull_uses_tar_not_scp_r(tmp_path: Path) -> None:
    """_scp_pull 用 tar 打包传输(非 scp -r),mock subprocess 验证调用序列。"""
    import tarfile
    from unittest.mock import MagicMock, patch

    parser = _make_parser()
    remote_outdir = "/tmp/test/out_abc123"

    # 构造一个真实的 tar.gz,mock scp 时把它"传输"到本地
    def fake_scp(args, **kwargs):  # type: ignore[no-untyped-def]
        # scp 命令:[scp, -q, host:remote_tar, local_tar]
        src = args[-2]
        dst = args[-1]
        if ".tar.gz" in src:
            # 把预制的 tar.gz 复制到本地目标
            # 先在 tmp 造一个 tar.gz,含 out_abc123/test.md
            fake_out = tmp_path / "fake_src" / "out_abc123"
            fake_out.mkdir(parents=True)
            (fake_out / "test.md").write_text("# tar mode content", encoding="utf-8")
            tar_path = tmp_path / "remote.tar.gz"
            with tarfile.open(tar_path, "w:gz") as tf:
                tf.add(fake_out, arcname="out_abc123")
            import shutil

            shutil.copy(tar_path, dst)
        return MagicMock(returncode=0)

    with patch("subprocess.run", side_effect=fake_scp):
        local_path = str(tmp_path / "out_abc123")
        parser._scp_pull(remote_outdir, local_path)

    # 验证解压后的产出存在(_scp_pull 解压到 local_path 的 parent 目录)
    # tar 含 out_abc123/test.md,解压到 tmp_path/ 下 → tmp_path/out_abc123/test.md
    extracted_md = tmp_path / "out_abc123" / "test.md"
    assert extracted_md.exists()
    assert extracted_md.read_text(encoding="utf-8") == "# tar mode content"


def test_scp_pull_tar_failure_raises(tmp_path: Path) -> None:
    """云机打包失败 → ParseError(corrupted)。"""
    import subprocess
    from unittest.mock import patch

    from parse.parsers import ParseError

    parser = _make_parser()

    def fail_on_tar(args, **kwargs):  # type: ignore[no-untyped-def]
        if "tar czf" in " ".join(args):
            raise subprocess.CalledProcessError(1, args, stderr="tar error")
        return None

    with patch("subprocess.run", side_effect=fail_on_tar):
        try:
            parser._scp_pull("/tmp/test/out_abc", str(tmp_path / "out_abc"))
            raise AssertionError("应抛 ParseError")
        except ParseError as e:
            assert e.error_class == "corrupted"


def test_scp_pull_cleans_remote_tar(tmp_path: Path) -> None:
    """拉回完成后清理云机 tar 包(即使拉回失败也要清理)。"""
    import tarfile
    from unittest.mock import MagicMock, patch

    parser = _make_parser()
    remote_outdir = "/tmp/test/out_clean123"

    rm_calls = []

    def fake_run(args, **kwargs):  # type: ignore[no-untyped-def]
        cmd = " ".join(args)
        if "tar czf" in cmd:
            return MagicMock(returncode=0)
        if args[0] == "scp":
            # 预制 tar.gz 到本地
            fake_out = tmp_path / "src" / "out_clean123"
            fake_out.mkdir(parents=True)
            (fake_out / "x.md").write_text("ok", encoding="utf-8")
            tar_path = tmp_path / "remote.tar.gz"
            with tarfile.open(tar_path, "w:gz") as tf:
                tf.add(fake_out, arcname="out_clean123")
            import shutil

            shutil.copy(tar_path, args[-1])
            return MagicMock(returncode=0)
        if "rm -f" in cmd:
            rm_calls.append(cmd)
            return MagicMock(returncode=0)
        return MagicMock(returncode=0)

    with patch("subprocess.run", side_effect=fake_run):
        parser._scp_pull(remote_outdir, str(tmp_path / "out_clean123"))

    # 验证有 rm -f 清理 tar 包的调用
    assert any("rm -f" in c and ".tar.gz" in c for c in rm_calls)
