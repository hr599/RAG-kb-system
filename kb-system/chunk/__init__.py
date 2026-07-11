"""chunk —— 切片管线（六规则 parent-child，设计文档 §4.4 / v2 §3.2）。

在解析+清洗（B 点）之后、索引（M3）之前：读已清洗的 content.md，按六规则切成
parent-child chunk，写 chunks 表 + parsed/{doc_id}/chunks.jsonl，status→chunked。

模块布局镜像 ingest/parse/clean：
    tokenizer.py  token 估算（CJK 感知，可插拔）
    splitter.py   六规则切分核心（纯函数，无 DB/IO）
    core.py       chunk_one() 单文档原子单元 + text_provider（dedup 用）
    runner.py     批处理编排
    cli.py        CLI 入口（--doc-id/--batch/--source/--limit/--sqlite/--dedup）
"""

from __future__ import annotations
