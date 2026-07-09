"""VLM 解析路径 —— 通过 SSH 驱动云 GPU 跑 MinerU(v2 §3.1/§3.2,设计文档 §4.1/§4.2)。

为什么 SSH 批处理而非 Celery:本机(PG/MinIO) + 云 GPU(AutoDL)分离架构,
云机是一次性实例,常驻 Celery broker 不划算。MinerU 一次性跑完(~1-2h),
SSH 推送→远端解析→拉回 是最贴合现实部署的模式。

工作流(per doc):
    1. scp 推原始文档到云机 workdir/{doc_id}.{ext}
    2. ssh 执行: mineru -p {doc_id}.{ext} -o out_{doc_id} -m auto
    3. scp 拉回产出: out_{doc_id}/*.md + *_content_list.json + images/
    4. 解析成 ParsedOutput(content_md / blocks / assets)

错误分类映射:
    - ssh 超时 → timeout
    - 文件加密(进程报错含 "encrypt"/"password")→ encrypted_pdf
    - 文件损坏(打不开)→ corrupted
    - 其他 → unknown
"""

from __future__ import annotations

import json
import logging
import re
import tempfile
from pathlib import Path
from uuid import UUID

from parse.parsers import ParsedOutput, ParseError
from parse.router import ParseRoute

logger = logging.getLogger(__name__)


class VlmParser:
    """VLM/MinerU 解析器,通过 SSH 驱动云 GPU。

    不在本机跑 MinerU(本地 4050 6G 放不下);所有解析在云机执行,
    本机只负责推原始文档、拉解析结果。

    Args:
        ssh_host: SSH Host 别名(~/.ssh/config,如 "autodl-gpu")。
        remote_workdir: 云机工作目录(推/拉的临时根)。
        timeout_sec: 单文档解析超时(超时 → ParseError timeout)。
    """

    route = ParseRoute.VLM

    def __init__(
        self,
        ssh_host: str = "autodl-gpu",
        remote_workdir: str = "/root/parse-work",
        timeout_sec: int = 900,  # MinerU 解析超时;cninfo 年报约 9 分钟/份
        backend: str = "pipeline",
    ) -> None:
        self.ssh_host = ssh_host
        self.remote_workdir = remote_workdir
        self.timeout_sec = timeout_sec
        # pipeline: 传统版面分析(权重小 ~570MB,文本层 PDF 够用)
        # hybrid-engine: VLM 高精度(权重 ~1.5-2GB,扫描件/复杂版面质量更好)
        self.backend = backend

    def parse(self, doc_id: UUID, raw_bytes: bytes, ext: str) -> ParsedOutput:
        """解析单个文档(scp 推 → ssh 跑 MinerU → scp 拉回)。"""
        ext = ext.lower().lstrip(".") or "pdf"
        remote_input = f"{self.remote_workdir}/{doc_id}.{ext}"
        remote_outdir = f"{self.remote_workdir}/out_{doc_id}"

        # 1. 推原始文档到云机
        self._scp_push(raw_bytes, remote_input)

        # 2. ssh 执行 MinerU
        stderr = self._ssh_run_mineru(remote_input, remote_outdir, doc_id)

        # 3. 拉回产出到本地临时目录,再解析
        with tempfile.TemporaryDirectory(prefix=f"parse_{doc_id}_") as tmpdir:
            local_out = Path(tmpdir) / f"out_{doc_id}"
            self._scp_pull(remote_outdir, str(local_out))
            return self._build_output(local_out, doc_id, stderr)

    # ── SSH/SCP 子操作(抽出便于单测 mock)──────────────────────────

    def _scp_push(self, raw_bytes: bytes, remote_path: str) -> None:
        """推送原始文档到云机。用临时文件 + scp。"""
        import subprocess

        ext = remote_path.rsplit(".", 1)[-1]
        with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as f:
            f.write(raw_bytes)
            local_tmp = f.name
        try:
            subprocess.run(
                ["scp", "-q", local_tmp, f"{self.ssh_host}:{remote_path}"],
                check=True,
                timeout=120,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as e:
            raise ParseError("corrupted", f"scp 推送失败: {e.stderr[:200]}") from e
        finally:
            Path(local_tmp).unlink(missing_ok=True)

    def _ssh_run_mineru(self, remote_input: str, remote_outdir: str, doc_id: UUID) -> str:
        """ssh 进云机执行 MinerU,返回 stderr(用于错误分类)。"""
        import subprocess

        cmd = (
            f"mkdir -p {self.remote_workdir} && "
            f"rm -rf {remote_outdir} && "
            f"cd {self.remote_workdir} && "
            f"bash -lc 'mineru -p {remote_input} -o {remote_outdir} -m auto -b {self.backend}' 2>&1"
        )
        try:
            result = subprocess.run(
                ["ssh", self.ssh_host, cmd],
                check=True,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
            )
            return result.stdout + result.stderr
        except subprocess.TimeoutExpired as e:
            raise ParseError("timeout", f"MinerU 超时(>{self.timeout_sec}s)") from e
        except subprocess.CalledProcessError as e:
            # MinerU 进程失败 → 根据输出分类
            output = (e.stdout or "") + (e.stderr or "")
            raise ParseError(self._classify_error(output), f"MinerU 失败: {output[:300]}") from e

    def _scp_pull(self, remote_outdir: str, local_path: str) -> None:
        """从云机拉回解析产出目录(tar 打包传输,解决多图文档 scp -r 慢的问题)。

        cninfo 年报产出可达 65MB / 347 张图,scp -r 逐文件建连极慢;
        改为云机 tar.gz 打包 → scp 单文件 → 本地解压,快一个数量级。

        Args:
            remote_outdir: 云机产出目录路径(如 /root/parse-work/out_{doc_id})
            local_path: 本地目标路径,解压后产出目录会出现在此(含 out_{doc_id} 子目录)
        """
        import subprocess
        import tarfile

        stem = Path(remote_outdir).name  # out_{doc_id}
        remote_tar = f"{self.remote_workdir}/{stem}.tar.gz"
        local_parent = Path(local_path).parent

        # 1. 云机打包(tar czf)
        try:
            subprocess.run(
                ["ssh", self.ssh_host, f"cd {self.remote_workdir} && tar czf {remote_tar} {stem}"],
                check=True,
                timeout=120,
                capture_output=True,
                text=True,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            raise ParseError("corrupted", f"云机打包失败: {e}") from e

        # 2. scp 拉回单文件
        local_tar = local_parent / f"{stem}.tar.gz"
        try:
            subprocess.run(
                ["scp", "-q", f"{self.ssh_host}:{remote_tar}", str(local_tar)],
                check=True,
                timeout=300,
                capture_output=True,
                text=True,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            raise ParseError("corrupted", f"scp 拉回失败: {e}") from e
        finally:
            # 清理云机 tar 包
            subprocess.run(
                ["ssh", self.ssh_host, f"rm -f {remote_tar}"],
                check=False,
                timeout=30,
                capture_output=True,
            )

        # 3. 本地解压
        try:
            with tarfile.open(local_tar, "r:gz") as tf:
                tf.extractall(local_parent)
        except (tarfile.TarError, OSError) as e:
            raise ParseError("corrupted", f"解压失败: {e}") from e
        finally:
            local_tar.unlink(missing_ok=True)

    # ── 产出解析(MinerU 目录结构 → ParsedOutput)────────────────────

    def _build_output(self, local_out: Path, doc_id: UUID, mineru_log: str) -> ParsedOutput:
        """把 MinerU 产出目录解析成 ParsedOutput。

        MinerU 2.x 产出结构:
            out_{doc_id}/
              {stem}.md                          ← content_md
              {stem}_content_list.json           ← blocks(按阅读顺序,type/bbox/page_idx)
              images/                            ← assets(图片/表格截图)
        """
        if not local_out.exists():
            raise ParseError("corrupted", f"MinerU 产出目录不存在: {local_out}")

        # 找 markdown 文件(可能有多层子目录)
        md_files = list(local_out.rglob("*.md"))
        if not md_files:
            raise ParseError("corrupted", "MinerU 产出未找到 .md 文件")
        content_md = md_files[0].read_text(encoding="utf-8")

        # 找 content_list.json(blocks)
        blocks: dict = {}
        json_files = list(local_out.rglob("*content_list.json")) + list(
            local_out.rglob("*_content_list.json")
        )
        if json_files:
            try:
                blocks = json.loads(json_files[0].read_text(encoding="utf-8"))
                # content_list 是 list,包装成 {blocks: [...]} 统一格式
                if isinstance(blocks, list):
                    blocks = {"blocks": blocks}
            except (json.JSONDecodeError, OSError):
                logger.warning("content_list.json 解析失败,blocks 留空")

        # 找 images/(assets)
        assets: dict[str, bytes] = {}
        for img_dir in local_out.rglob("images"):
            if img_dir.is_dir():
                for img in img_dir.iterdir():
                    if img.is_file():
                        assets[img.name] = img.read_bytes()
                break  # 只取第一个 images 目录

        logger.info(
            "VlmParser: doc_id=%s 解析产出 md=%d字符 blocks=%d assets=%d",
            doc_id,
            len(content_md),
            len(blocks.get("blocks", [])),
            len(assets),
        )
        return ParsedOutput(content_md=content_md, blocks=blocks, assets=assets)

    def _classify_error(self, output: str) -> str:
        """根据 MinerU 输出文本分类错误(parse_failures.error_class 枚举)。"""
        output_lower = output.lower()
        if re.search(r"encrypt|password|权限|加密", output_lower):
            return "encrypted_pdf"
        if re.search(
            r"corrupt|损坏|not a valid|invalid|not a pdf|cann?ot open|failed to open", output_lower
        ):
            return "corrupted"
        if re.search(r"out of memory|oom|too large", output_lower):
            return "oversized"
        return "unknown"

    def cleanup_remote(self, doc_id: UUID) -> None:
        """清理云机上的临时文件(批处理完成后调)。"""
        import subprocess

        remote_input_glob = f"{self.remote_workdir}/{doc_id}.*"
        remote_outdir = f"{self.remote_workdir}/out_{doc_id}"
        try:
            subprocess.run(
                ["ssh", self.ssh_host, f"rm -rf {remote_input_glob} {remote_outdir}"],
                check=False,
                timeout=60,
                capture_output=True,
            )
        except subprocess.TimeoutExpired:
            logger.warning("清理云机临时文件超时 doc_id=%s", doc_id)


__all__ = ["VlmParser"]
