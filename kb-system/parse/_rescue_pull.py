"""抢救脚本：从云机拉回已有 MinerU 产出但 scp 失败的文档。

用法：
    cd kb-system
    python -m parse._rescue_pull
"""
from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path
from uuid import UUID

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from ingest.config import get_settings
from ingest.models import Document
from parse.parsers.vlm import VlmParser
from parse.storage import MinioParsedStorage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)

RESCUE_IDS = [
    "297ed253-35a9-441f-b522-bc42ca584312",
    "d7b774b6-7e1f-49fd-84d5-243c2c0a212c",
    "fac3cbd3-d560-4568-a847-d0ad99342e03",
]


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

    ok = 0
    fail = 0
    for doc_id_str in RESCUE_IDS:
        doc_id = UUID(doc_id_str)
        doc = session.get(Document, doc_id)
        if doc is None:
            logger.error("doc_id=%s 不存在", doc_id)
            fail += 1
            continue
        if doc.status == "parsed":
            logger.info("doc_id=%s 已 parsed，跳过", doc_id)
            ok += 1
            continue

        remote_outdir = f"{vlm.remote_workdir}/out_{doc_id}"
        logger.info("抢救 doc_id=%s：拉回 %s", doc_id, remote_outdir)

        try:
            with tempfile.TemporaryDirectory(prefix=f"rescue_{doc_id}_") as tmpdir:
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
                logger.info("doc_id=%s 抢救成功！md=%d字符 assets=%d",
                            doc_id, len(output.content_md), len(output.assets))
                ok += 1
        except Exception:
            logger.exception("doc_id=%s 抢救失败", doc_id)
            session.rollback()
            fail += 1

    print(f"\n抢救完成：成功={ok} 失败={fail}")
    session.close()
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
