"""A 方案 步骤1 —— 把待解析 arxiv PDF 批量推到云机 + 上传 id 清单。

从 PG 拿 status=ingested 的 arxiv 文档,逐份从 MinIO raw 桶取字节,
写到本地临时目录 {doc_id}.pdf,tar 打包一次性 scp 到云机,解包到 workdir。
同时上传 ids.txt(精确清单),云机 runner 只按清单跑,不误碰已解析的。

用法:
    cd kb-system
    export DATABASE_URL=... MINIO_ENDPOINT=...
    python -m parse._arxiv_push
"""

from __future__ import annotations

import logging
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from ingest.config import get_settings
from ingest.models import Document
from ingest.storage import raw_object_key
from parse.storage import MinioParsedStorage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> int:
    settings = get_settings()
    engine = create_engine(settings.database_url, future=True)
    Session = sessionmaker(bind=engine, future=True)
    session = Session()
    storage = MinioParsedStorage(settings)

    ssh_host = settings.parse_ssh_host
    workdir = settings.parse_remote_workdir

    # 1. 拿待解析 arxiv 文档
    rows = session.execute(
        select(Document.doc_id, Document.sha256)
        .where(Document.source == "arxiv", Document.status == "ingested")
        .order_by(Document.doc_id)
    ).all()
    session.close()
    logger.info("待推送 arxiv 文档: %d 份", len(rows))
    if not rows:
        print("无待推送文档")
        return 0

    with tempfile.TemporaryDirectory(prefix="arxiv_push_") as tmpdir:
        tmp = Path(tmpdir)
        ids: list[str] = []
        missing = 0
        for doc_id, sha256 in rows:
            key = raw_object_key("arxiv", sha256, "pdf")
            raw = storage.read_raw_by_key(key)
            if raw is None:
                logger.warning("raw 缺失 doc_id=%s key=%s", doc_id, key)
                missing += 1
                continue
            (tmp / f"{doc_id}.pdf").write_bytes(raw)
            ids.append(str(doc_id))

        # ids.txt 清单(用 write_bytes 避免 Windows 文本模式把 \n 转成 \r\n,
        # 否则 bash read 会把 \r 带进文件名 → mineru 找不到 {id}\r.pdf)
        (tmp / "arxiv_ids.txt").write_bytes(("\n".join(ids) + "\n").encode("utf-8"))

        # tar 打包
        tar_path = tmp / "_push.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for f in tmp.iterdir():
                if f.name == "_push.tar.gz":
                    continue
                tf.add(f, arcname=f.name)
        size_mb = tar_path.stat().st_size / 1e6
        logger.info("打包完成: %d 份 PDF, %.1f MB (raw 缺失 %d)", len(ids), size_mb, missing)

        # scp 推云机
        remote_tar = f"{workdir}/_push.tar.gz"
        subprocess.run(
            ["ssh", ssh_host, f"mkdir -p {workdir}"], check=True, timeout=60, capture_output=True
        )
        logger.info("scp 推送 tar → %s:%s ...", ssh_host, remote_tar)
        subprocess.run(
            ["scp", "-q", str(tar_path), f"{ssh_host}:{remote_tar}"],
            check=True,
            timeout=1800,
            capture_output=True,
            text=True,
        )
        # 云机解包
        logger.info("云机解包 ...")
        subprocess.run(
            ["ssh", ssh_host, f"cd {workdir} && tar xzf _push.tar.gz && rm -f _push.tar.gz && ls *.pdf | wc -l"],
            check=True,
            timeout=300,
            capture_output=True,
            text=True,
        )

    print(f"\n推送完成: {len(ids)} 份 PDF + arxiv_ids.txt 已上传到 {ssh_host}:{workdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
