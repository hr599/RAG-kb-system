"""SQLAlchemy 2.0 ORM 模型（设计文档 §3.3）。

六张表，对应四层存储中的「结构化层」（PostgreSQL）：
    documents       文档 manifest，单一真值源（§3.3.1）
    chunks          切片，parent-child 结构（§3.3.2）
    doc_acl         文档级 ACL（§3.3.3）
    user_groups     用户-组归属（§3.3.3）
    audit_log       审计日志，只追加（§3.3.4）
    parse_failures  解析失败分类（§3.3.5）

注意：UUID/ARRAY 为 PostgreSQL 专有类型；Alembic 迁移针对 PG 方言。
单测若用 sqlite，需经 Base.metadata 在 sqlite 上建表（sqlite 无原生 ARRAY/UUID，
SQLAlchemy 会回退到 VARCHAR/JSON），仅用于验证 ORM 逻辑，不验证 PG 方言。
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    Uuid,
    false,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, INET
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import JSON

# 跨方言类型适配：
# - Uuid（SQLAlchemy 2.0 内置）：PG 渲染为原生 UUID，sqlite 渲染为 CHAR(32)，
#   并自动处理 Python UUID 对象的 bind/result 转换。
# - TextArrayType：PG 用 ARRAY(Text)，sqlite 回退到 JSON（原生支持 list）。
# - BigIntIdentity：PG 用 BIGSERIAL（BigInteger），sqlite 回退到 INTEGER——
#   sqlite 的 rowid 自增只对 INTEGER PRIMARY KEY 生效，BigInteger 渲染的 BIGINT
#   不触发自增（NOT NULL constraint failed）。审计/job 日志的自增主键用它。
# 这样 ORM 既能在生产 PG 上用强类型，又能在 sqlite 单测库上建表跑逻辑。
# PG 方言正确性（gen_random_uuid / UUID[] 等）靠 alembic 迁移在真 PG 上验证。
TextArrayType = ARRAY(Text).with_variant(JSON(), "sqlite")
BigIntIdentity = BigInteger().with_variant(Integer(), "sqlite")


class Base(DeclarativeBase):
    """声明式基类。所有模型继承自此。"""


class Document(Base):
    """文档 manifest（§3.3.1）——单一真值源。

    sha256 UNIQUE 实现天然去重（内容指纹，职责单一：只管去重）；
    logical_key + version + is_current 是版本治理三元组（migration 0003）：
    身份（logical_key）、行内版本号（version）、当前生效指针（is_current），
    每版本一行 + 指针切换，不再单行 UPDATE version；
    acl_version 是三层 ACL 第 3 层兜底校验缓存 key 的一部分，bump 即失效（§6.1）；
    status 驱动异步管线流转。
    """

    __tablename__ = "documents"

    # 应用层用 uuid4 生成默认值（跨方言）；迁移脚本里另保留 PG 的 gen_random_uuid() server_default 供 raw SQL
    doc_id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    sha256: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    uri: Mapped[str | None] = mapped_column(Text)
    mime: Mapped[str | None] = mapped_column(Text)
    size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    tenant_id: Mapped[str] = mapped_column(
        Text, nullable=False, default="default", server_default="default"
    )
    # 0 普通 / 1 重要 / 2 核心（分类分级前置）
    classification: Mapped[int] = mapped_column(
        SmallInteger, nullable=False, default=0, server_default="0"
    )
    acl_groups: Mapped[list[str]] = mapped_column(TextArrayType, nullable=False, default=list)
    acl_version: Mapped[int] = mapped_column(
        BigInteger, nullable=False, default=1, server_default="1"
    )
    # ingested→parsed→chunked→indexed | failed
    status: Mapped[str] = mapped_column(
        Text, nullable=False, default="ingested", server_default="ingested"
    )
    # 行内版本号：每版本一行。原子切换靠 is_current 指针（旧行翻 false、新行 true），
    # 不再单行 UPDATE version（sha256 UNIQUE 下内容变必落新行，单行 bump 不可行）。
    # UNIQUE(logical_key, version) 由 migration 0003 建立（防同逻辑文档版本号冲突）。
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1, server_default="1")
    # 逻辑文档键：业务身份键，同一业务文档所有版本共享。开发期兜底取 sha256
    # （退化为现状：每行独占一逻辑文档，version=1 永不 bump）；私有化由连接器
    # 提供真实业务键（文件路径 / SEC accession / arxiv ID）时版本治理激活。
    logical_key: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    # 当前生效版本指针：原子切换对象。旧版本 is_current=false 保留为历史（血缘/审计）。
    is_current: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default="true"
    )
    parent_uri: Mapped[str | None] = mapped_column(Text)
    # 上传者（自服务层模块 C）：用户上传的文档记录归属人，供"我的文档"列表。
    # 连接器文档 owner 为 NULL（靠 source/acl_groups，无上传者概念）。migration 0008。
    owner_id: Mapped[str | None] = mapped_column(Text, nullable=True, index=True)
    # 软删除时间戳（migration 0009）：非 NULL = 已下架（is_current 也为 false）。
    # 区分版本候选（is_current=false 但 archived_at=NULL）。软删可恢复（清本字段+翻回 is_current）。
    archived_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # 清洗标志位（位标记）：1=去页眉页脚 2=去乱码 4=过滤空块 8=近似去重保留（clean 模块）
    cleaning_flags: Mapped[int] = mapped_column(
        SmallInteger, nullable=False, default=0, server_default="0"
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )
    acl_entries: Mapped[list[DocAcl]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Document doc_id={self.doc_id} sha256={self.sha256[:8]}… source={self.source} status={self.status}>"


class Chunk(Base):
    """切片（§3.3.2）——parent-child 结构，命中 child、回填 parent 上下文（§5.1）。"""

    __tablename__ = "chunks"
    __table_args__ = (Index("ix_chunks_doc_id", "doc_id"),)

    chunk_id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    doc_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("documents.doc_id", ondelete="CASCADE"), nullable=False
    )
    parent_chunk_id: Mapped[UUID | None] = mapped_column(Uuid)
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    token_count: Mapped[int | None] = mapped_column(Integer)
    # text/table/figure/code
    chunk_type: Mapped[str] = mapped_column(
        Text, nullable=False, default="text", server_default="text"
    )
    md_uri: Mapped[str] = mapped_column(Text, nullable=False)
    indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # chunk 级近似去重（clean.dedup，MinHash 签名）
    dedup_key: Mapped[str | None] = mapped_column(String(32))
    is_duplicate: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="false"
    )
    # 仅回填 parent（被某 child 的 parent_chunk_id 指向的 section parent），不进索引。
    # 切分时即知（chunk_one 标），避免索引/对账每次跑反连接子查询（progress §7.5 H2）。
    # 索引口径：indexable = NOT is_parent AND NOT is_duplicate AND chunk_type!='figure'。
    is_parent: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="false"
    )

    document: Mapped[Document] = relationship(back_populates="chunks")


class DocAcl(Base):
    """文档级 ACL（§3.3.3）。第 3 层兜底校验联查本表与 user_groups。"""

    __tablename__ = "doc_acl"

    doc_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("documents.doc_id", ondelete="CASCADE"), primary_key=True
    )
    group_id: Mapped[str] = mapped_column(Text, primary_key=True)
    # 1=读
    perm: Mapped[int] = mapped_column(SmallInteger, nullable=False, default=1, server_default="1")

    document: Mapped[Document] = relationship(back_populates="acl_entries")


class UserGroup(Base):
    """用户-组归属（§3.3.3）。模拟组织架构的数据基础。"""

    __tablename__ = "user_groups"

    user_id: Mapped[str] = mapped_column(Text, primary_key=True)
    group_id: Mapped[str] = mapped_column(Text, primary_key=True)


class AuditLog(Base):
    """审计日志（§3.3.4）。只追加；按月分区；≥6 个月在线 + 归档 MinIO。

    M1 仅建表结构，写入逻辑在 M5（安全验收）落地。
    """

    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(BigIntIdentity, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    user_id: Mapped[str | None] = mapped_column(Text)
    # query/view_doc/export/acl_change/admin_op
    action: Mapped[str | None] = mapped_column(Text)
    query_text: Mapped[str | None] = mapped_column(Text)
    retrieved_chunk_ids: Mapped[list[UUID] | None] = mapped_column(
        ARRAY(Uuid).with_variant(JSON(), "sqlite")
    )
    answer_sha256: Mapped[str | None] = mapped_column(String(64))
    model: Mapped[str | None] = mapped_column(Text)
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    # PG 列是 inet（migration 0001）；ORM 原误标 Text → 写入时 VARCHAR↔inet DatatypeMismatch
    # （§5.36 真跑发现）。改 INET + sqlite Text 变体，与 DB schema 一致、跨库兼容。
    client_ip: Mapped[str | None] = mapped_column(INET().with_variant(Text(), "sqlite"))
    denied: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    # M9 §10.2：每请求唯一 id，供 feedback 回链本行取全链路快照（migration 0006 加列）
    request_id: Mapped[UUID | None] = mapped_column(Uuid, index=True)


class ParseFailure(Base):
    """解析失败分类（§3.3.5）。每日汇总进人工复核队列；失败率 >3% 暂停批处理。

    M1 仅建表结构，写入逻辑在 M2（解析达产）落地。
    """

    __tablename__ = "parse_failures"

    doc_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("documents.doc_id", ondelete="CASCADE"), primary_key=True
    )
    # encrypted_pdf / corrupted / oversized / timeout / unknown
    error_class: Mapped[str] = mapped_column(Text, nullable=False)
    error_msg: Mapped[str | None] = mapped_column(Text)
    retry_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    first_failed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    last_failed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class CleaningDiscard(Base):
    """清洗丢弃件记录（clean 模块，M2 清洗环节）。

    与 parse_failures 解耦：清洗丢弃不污染"失败率 >3% 暂停批处理"逻辑。
    discard_reason 枚举：empty / too_short / garbled / duplicate_near / duplicate_exact。
    """

    __tablename__ = "cleaning_discards"

    doc_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("documents.doc_id", ondelete="CASCADE"), primary_key=True
    )
    discard_reason: Mapped[str] = mapped_column(Text, nullable=False)
    detail: Mapped[str | None] = mapped_column(Text)
    detected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class JobLog(Base):
    """运维 job 历史记录（progress §5.24 对账 job 化）。

    只追加表。记录每次对账/批处理 job 的起止时间、状态、计数与细节。
    不与 audit_log 合并——audit_log 是查询审计（query_text/answer_sha256），
    job_log 是运维 job 专用（pg_count/milvus_count/consistent）。

    migration 0005 建表。status 枚举：ok / mismatch / error（对账三态）。
    """

    __tablename__ = "job_log"

    id: Mapped[int] = mapped_column(BigIntIdentity, primary_key=True, autoincrement=True)
    # reconcile / index_batch / acl_refresh / eval_gate
    job_type: Mapped[str] = mapped_column(Text, nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finished_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    # ok / mismatch / error
    status: Mapped[str] = mapped_column(Text, nullable=False)
    # 对账三方计数（非对账 job 留 NULL）
    pg_count: Mapped[int | None] = mapped_column(Integer)
    milvus_count: Mapped[int | None] = mapped_column(Integer)
    es_count: Mapped[int | None] = mapped_column(Integer)
    consistent: Mapped[bool | None] = mapped_column(Boolean)
    milvus_tolerance: Mapped[int | None] = mapped_column(Integer)
    detail: Mapped[str | None] = mapped_column(Text)


class Feedback(Base):
    """用户反馈（M9 §10.2 反馈闭环 / 设计 §8.5）。只追加。

    通过 request_id 回链 audit_log 取全链路快照（query_text / retrieved_chunk_ids /
    answer_sha256）——反馈本身只存"评价"，快照复用 audit_log，不重复落 prompt/答案全文。
    差评(rating=-1)带 bad_reason + 可选 wrong_ref_n（纠错指哪个 [n] 引用错），是月度评审
    定位根因、补 golden 的输入（见 eval/_feedback_cycle.py）。migration 0006 建表。
    """

    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(BigIntIdentity, primary_key=True, autoincrement=True)
    # 回链 audit_log.request_id（同一请求）；索引供 /feedback 查快照
    request_id: Mapped[UUID | None] = mapped_column(Uuid, index=True)
    user_id: Mapped[str | None] = mapped_column(Text)
    rating: Mapped[int] = mapped_column(SmallInteger, nullable=False)  # +1 👍 / -1 👎
    # 差评根因分类：wrong_citation / missing_info / hallucination / off_topic / other
    bad_reason: Mapped[str | None] = mapped_column(Text)
    wrong_ref_n: Mapped[int | None] = mapped_column(Integer)  # 纠错：哪个 [n] 引用错
    note: Mapped[str | None] = mapped_column(Text)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class UserAccount(Base):
    """账户（自服务与管理层 §3.3）。

    dev 轻量自建认证：含 password_hash（argon2id）。生产换 IdP 后此列废弃，表降级为
    IdP 身份投影（clearance/is_admin/can_upload 是 app 专属属性，IdP 不管）。
    clearance 从此处持久化（替掉 acl_seed.TEST_USERS 常量）；groups 仍查 user_groups
    （每请求实时查——红线2 用户侧撤销即时性来源）。注意与 authz/core.py 的 User
    dataclass（运行期内存对象）区分：本表是持久化账户，User 是检索主体快照。
    migration 0007 建表 + backfill 5 个 TEST_USERS。
    """

    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(Text, primary_key=True)
    email: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    display_name: Mapped[str | None] = mapped_column(Text)
    password_hash: Mapped[str | None] = mapped_column(Text)  # dev 自建认证；生产废弃
    clearance: Mapped[int] = mapped_column(SmallInteger, nullable=False, default=0, server_default="0")
    is_admin: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=false())
    can_upload: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=false())
    tenant_id: Mapped[str] = mapped_column(Text, nullable=False, default="default", server_default="default")
    disabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=false())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Group(Base):
    """组实体（自服务与管理层 §4.1）。把 user_groups/doc_acl 的自由 group_id 实体化。"""

    __tablename__ = "groups"

    group_id: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


__all__ = [
    "AuditLog",
    "Base",
    "Chunk",
    "CleaningDiscard",
    "DocAcl",
    "Document",
    "Feedback",
    "Group",
    "JobLog",
    "ParseFailure",
    "UserAccount",
    "UserGroup",
]
