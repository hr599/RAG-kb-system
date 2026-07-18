"""应用配置（pydantic-settings，从 .env 读取）。

字段对齐 .env.example。运行期：生产用 docker-compose 注入；本地开发用 .env。
测试期：用 Settings() 的默认值或 monkeypatch 覆盖，不读真实 .env。
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """运行配置。

    所有字段都有默认值，确保 `Settings()` 在无 .env 时也能构造（测试友好）。
    生产部署通过环境变量覆盖。
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── PostgreSQL（manifest / 权限 / 审计）──────────────────────────
    postgres_host: str = "postgres"
    postgres_port: int = 5432
    postgres_db: str = "kb"
    postgres_user: str = "kb"
    postgres_password: str = "change-me"
    # 业务层连接串（SQLAlchemy URL）；优先使用 DATABASE_URL 环境变量
    database_url: str = Field(
        default="postgresql+psycopg://kb:change-me@postgres:5432/kb",
        validation_alias="DATABASE_URL",
    )

    # ── Redis（Celery broker + LiteLLM 缓存）─────────────────────────
    redis_host: str = "redis"
    redis_port: int = 6379
    redis_url: str = "redis://redis:6379/0"
    celery_broker_url: str = "redis://redis:6379/1"

    # ── MinIO（原始层 + 解析层）──────────────────────────────────────
    minio_endpoint: str = "minio:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_secure: bool = False
    minio_bucket_raw: str = "kb-raw"
    minio_bucket_parsed: str = "kb-parsed"

    # ── Elasticsearch / Milvus / TEI（M3+ 使用，M1 声明不连接）───────
    elasticsearch_url: str = "http://elasticsearch:9200"
    # ES 基础认证（compose 用 ELASTIC_PASSWORD；空用户名=不带认证，兼容无鉴权集群）
    elasticsearch_user: str = "elastic"
    elasticsearch_password: str = "change-me"
    milvus_host: str = "milvus"
    milvus_port: int = 19530
    tei_embed_url: str = "http://tei-embed:80"
    tei_rerank_url: str = "http://tei-rerank:80"

    # ── LiteLLM（office_synth 连接器用 chat-cheap）──────────────────
    litellm_master_key: str = "sk-internal-change-me"
    litellm_base_url: str = "http://litellm:4000"
    # 生成层 LLM max_tokens（审视 rev2：deepseek-v4-pro 是推理模型，小 max_tokens 正文为空；
    # 真跑发现 1024 时 reasoning 耗尽 token 导致 content="" → GeneratorError 降级拒答。
    # 4096 时长推理链会吃掉预算致正文被截断 → 提到 8192（reasoning 长时正文仍有余量），
    # 经环境变量 GEN_MAX_TOKENS 可调）
    gen_max_tokens: int = 8192

    # ── 应用 ────────────────────────────────────────────────────────
    app_env: str = "dev"
    app_log_level: str = "INFO"
    # 自服务层 session token HMAC 签名密钥（草图 §3.4 dev 轻量自建认证）。
    # 生产必经 env 注入强随机值；dev 默认值仅供本地。密钥零落盘：只从 env 读，不写日志。
    session_secret: str = "dev-insecure-session-secret-change-in-prod"
    # session token 有效期（秒），默认 12h
    session_ttl_sec: int = 43200

    # ── 入库（M1）───────────────────────────────────────────────────
    # 连接器断点续传 state 文件存放目录
    ingest_state_dir: Path = Path(".ingest-state")
    # 默认请求限速（秒/请求），巨潮等需 ≤2 req/s → min_interval 0.5s
    ingest_min_request_interval: float = 0.5

    # ── 解析（M2）───────────────────────────────────────────────────
    # 单文档解析超时秒数（v2 §3.4：>10min 判超时）
    parse_doc_timeout_sec: int = 600
    # 批处理失败率阈值（v2 §3.4：失败率 >3% 暂停）
    parse_max_failure_rate: float = 0.03
    # PDF 文本层判定阈值（v2 §3.1：可提取字符占比 >70% → fast path）
    parse_pdf_text_ratio: float = 0.7
    # 云 GPU SSH Host（~/.ssh/config 别名；本机 → AutoDL 云机，SSH 批处理驱动）
    parse_ssh_host: str = "autodl-gpu"
    # 云机解析工作目录（推送原始文档 / MinerU 产出的临时根）
    parse_remote_workdir: str = "/root/parse-work"

    # ── 切分（M3，设计文档 §4.4 / v2 §3.2）─────────────────────────
    # parent chunk（section）token 上限；超限截断，仅供回填上下文
    chunk_parent_max_tokens: int = 3000
    # child chunk 目标 token 数（RecursiveCharacterTextSplitter 目标粒度）
    chunk_child_target_tokens: int = 512
    # child chunk 重叠比例（overlap = target * ratio）
    chunk_child_overlap_ratio: float = 0.15
    # 超大表格按行分块的单块 token 上限（每块重复表头）
    chunk_table_max_tokens: int = 512
    # 硬化：token 数 < 此值的 section 合并进相邻 section（治过度分段，见 progress §5.9）
    chunk_min_section_tokens: int = 200

    # ── 索引（M3，设计文档 §5.1 / v2 §4）──────────────────────────
    # Milvus collection 名（dense+sparse 混合）
    milvus_collection: str = "kb_chunks"
    # BGE-M3 dense 维度
    embed_dim: int = 1024
    # TEI embedding 批大小。v2 §4.3 定 64，但部署的 TEI max_client_batch_size=32
    # （超限 422 Unprocessable Entity），故取 32 贴合部署上限。
    index_embed_batch: int = 32
    # 是否写 sparse 向量（BGE-M3 双输出）。默认 False：vanilla TEI serving BGE-M3 不暴露
    # SPLADE sparse（/embed_sparse 返回 424 "not an embedding model with SPLADE pooling"），
    # BGE-M3 原生 lexical 需 FlagEmbedding 单独服务（记为 deploy 待办）。M3 走 Milvus 纯 dense
    # + ES BM25 提供词法信号，跨引擎 RRF 仍成立（§5.2）；库内 dense+sparse RRF 待 sparse 服务就位。
    index_enable_sparse: bool = False
    # ES 索引名（BM25 + ik + acl_groups）
    es_index: str = "kb_chunks"
    # 索引批处理失败率阈值（对齐 parse/chunk 护栏）
    index_max_failure_rate: float = 0.03
    # §5.25 D3：Milvus HNSW 索引参数（建索引时定，改了需 drop+recreate+reindex）。
    # 默认值 = 原硬编码值（零行为变化）。调大 M/efConstruction 增召回但增建索时间/内存。
    milvus_hnsw_m: int = 16
    milvus_hnsw_ef_construction: int = 200
    # 查询时 efSearch 基数（search param ef = max(this, limit*4)）。运行时可调，无需重建。
    milvus_search_ef_base: int = 64

    # ── 检索（M4，设计文档 §5 / v2 §5）──────────────────────────────
    # 跨引擎 RRF 常数（k=60 起步，golden set 调参，可降 30–40）
    retrieval_rrf_k: int = 60
    # 每引擎召回候选上限（ES size / Milvus limit）
    retrieval_candidate_size: int = 100
    # 融合 + ACL 后进 rerank 的候选上限
    retrieval_fuse_top: int = 50
    # rerank 输出（最终交付 chunk 数）
    retrieval_top_k: int = 8
    # rerank top-1 低于此判拒答（起步 0.3）
    retrieval_rerank_min_score: float = 0.3
    # HyDE 触发阈值（top-10 rerank 全低于则二次检索）——占位，本轮未用
    # 注：always 模式忽略此阈值（首轮即融合 hyde 臂，无 refused 触发条件）
    retrieval_hyde_threshold: float = 0.3
    # HyDE 模式（M4 Phase 3，§5.35）：off | fallback | always。生产 toggle（env RETRIEVAL_HYDE_MODE），
    # 端点/eval 可 per-request 覆盖。always-on 闭语义鸿沟但每请求加一次 LLM 调用，默认保守 off。
    retrieval_hyde_mode: str = "off"

    def sqlite_memory_url(self) -> str:
        """单测用：返回 sqlite 内存库连接串（PG 专有类型会方言回退）。"""
        return "sqlite:///:memory:"


def get_settings() -> Settings:
    """获取 Settings 单例（可被测试 monkeypatch 覆盖）。"""
    return Settings()


__all__ = ["Settings", "get_settings"]
