"""clean 包：数据清洗环节（插入 M2 解析管线 B 点）。

子模块：
    rules     文档级清洗规则（纯函数，作用于 content.md）
    pipeline  清洗管线编排（串接 rules + 丢弃件入表）
    dedup     chunk 级 MinHash 近似去重（chunking 后、索引前）

定位见 clean/README.md。M2 解析产出 content.md 后、chunking 前执行。
"""

__version__ = "0.1.0"
