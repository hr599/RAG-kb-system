"""parse 包：解析路由 + 解析器 + 批处理编排。

M2（v2 §3，设计文档 §4）落地。SSH 驱动云 GPU 跑 MinerU（非 Celery，因
本机 PG/MinIO + 云 GPU 分离架构）。模块定位见 parse/README.md。

    router.py     路由判定（ext/mime → 5 条路径）
    storage.py    ParsedStorage 协议 + MinioParsedStorage（parsed 桶）
    core.py       parse_one() 单文档解析原子单元 + 失败处理
    parsers/      各路径解析器（本轮 VLM 落地，CPU 路径后续补）
    runner.py     批处理编排 + 失败率监控（>3% 暂停）
    cli.py        CLI 入口（--doc-id / --batch / --route-only）
"""

__version__ = "0.1.0"
