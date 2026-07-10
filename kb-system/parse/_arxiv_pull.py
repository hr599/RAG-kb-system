"""A 方案 步骤3 —— 从云机拉回 MinerU 产出 → 写 MinIO + 更新 PG status=parsed。

按 arxiv_ids.txt(或 PG 里 status=ingested 的 arxiv)逐份:
    - 云机 out_{doc_id} 有 .md → tar 拉回 → 写 content.md/blocks/assets → status=parsed
    - 无产出 → 记 parse_failures(error_class=unknown)+ status=failed
幂等:已 parsed 的跳过。可反复运行(比如 runner 还没全跑完时先拉一批)。

用法:
    cd kb-system
    export DATABASE_URL=... MINIO_ENDPOINT=...
    python -m parse._arxiv_pull
"""

from __future__ import annotations

import logging
import subprocess
import sys
import tempfile
from pathlib import Path
from uuid import UUID

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from ingest.config import get_settings
from ingest.models import Document
from parse.core import _record_failure
from parse.parsers import ParseError
from parse.parsers.vlm import VlmParser
from parse.storage import MinioParsedStorage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _remote_has_md(vlm: VlmParser, doc_id: UUID) -> bool:
    """云机上 out_{doc_id} 是否有 .md 产出(递归查)。"""
    out = f"{vlm.remote_workdir}/out_{doc_id}"
    r = subprocess.run(
        ["ssh", vlm.ssh_host, f"find {out} -name '*.md' 2>/dev/null | head -1"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    return bool(r.stdout.strip())


def main() -> int:
    settings = get_settings()
    engine = create_engine(settings.database_url, future=True)
    Session = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    session = Session()
    storage = MinioParsedStorage(settings)
    vlm = VlmParser(
        ssh_host=settings.parse_ssh_host,
        remote_workdir=settings.parse_remote_workdir,
    )

    doc_ids = list(
        session.scalars(
            select(Document.doc_id)
            .where(Document.source == "arxiv", Document.status == "ingested")
            .order_by(Document.doc_id)
        )
    )
    logger.info("待拉回 arxiv 文档: %d 份", len(doc_ids))

    ok = 0
    no_out = 0
    err = 0
    for doc_id in doc_ids:
        doc = session.get(Document, doc_id)
        if doc is None or doc.status == "parsed":
            continue
        if not _remote_has_md(vlm, doc_id):
            no_out += 1
            continue  # runner 可能还没跑到,留 ingested 下次再拉

        remote_outdir = f"{vlm.remote_workdir}/out_{doc_id}"
        try:
            with tempfile.TemporaryDirectory(prefix=f"pull_{doc_id}_") as tmpdir:
                local_out = Path(tmpdir) / f"out_{doc_id}"
                vlm._scp_pull(remote_outdir, str(local_out))
                output = vlm._build_output(local_out, doc_id, "")
                storage.write_content_md(doc_id, output.content_md)
                if output.blocks:
                    storage.write_blocks(doc_id, output.blocks)
                for name, asset_bytes in output.assets.items():
                    storage.write_asset(doc_id, name, asset_bytes)
                doc.status = "parsed"
                session.commit()
                ok += 1
                if ok % 10 == 0:
                    logger.info("已拉回 %d 份 ...", ok)
        except ParseError as e:
            _record_failure(session, doc, e.error_class, e.message)
            session.commit()
            err += 1
            logger.warning("doc_id=%s 拉回失败: %s", doc_id, e)
        except Exception as e:  # noqa: BLE001
            _record_failure(session, doc, "unknown", f"{type(e).__name__}: {e}")
            session.commit()
            err += 1
            logger.exception("doc_id=%s 拉回异常", doc_id)

    print(f"\n拉回完成: parsed={ok} 无产出(待跑)={no_out} 失败={err}")
    session.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
