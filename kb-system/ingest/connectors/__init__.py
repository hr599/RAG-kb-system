"""连接器包：7 类公开数据源连接器（v2 §2.1）。

    base           抽象基类 + 断点续传契约
    cninfo         巨潮资讯（400 PDF）
    sec_edgar      SEC EDGAR（150）
    govstandards   国标/政策（100）
    arxiv          arXiv bulk（100）
    enron          Enron 邮件（100）
    github         GitHub docs+src（50）
    office_synth   LLM 合成 Office（100）

每个连接器一个 CLI 入口：python -m ingest.connectors.<name> [--limit N] [--resume] [--dry-run]
"""

from ingest.connectors.base import BaseConnector, ConnectorState, RawDoc, RunStats

__all__ = ["BaseConnector", "ConnectorState", "RawDoc", "RunStats"]
