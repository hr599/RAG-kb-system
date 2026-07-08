"""ingest 包：多源连接器 + 入库（M1，v2 §2）。

子模块：
    config   运行配置（pydantic-settings）
    models   SQLAlchemy ORM（设计文档 §3.3 六张表）
    db       engine / session 工厂
    storage  MinIO 原始层封装（RawStorage 协议）
    core     入库核心 ingest_one()：SHA256 去重 + MinIO 写入 + manifest 落库
    acl_seed 模拟 ACL 赋权脚本（v2 §2.3）
    connectors/ 7 类数据源连接器

里程碑定位见 ingest/README.md。
"""

__version__ = "0.1.0"
