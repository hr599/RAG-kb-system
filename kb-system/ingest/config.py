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
    milvus_host: str = "milvus"
    milvus_port: int = 19530
    tei_embed_url: str = "http://tei-embed:80"
    tei_rerank_url: str = "http://tei-rerank:80"

    # ── LiteLLM（office_synth 连接器用 chat-cheap）──────────────────
    litellm_master_key: str = "sk-internal-change-me"
    litellm_base_url: str = "http://litellm:4000"

    # ── 应用 ────────────────────────────────────────────────────────
    app_env: str = "dev"
    app_log_level: str = "INFO"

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

    def sqlite_memory_url(self) -> str:
        """单测用：返回 sqlite 内存库连接串（PG 专有类型会方言回退）。"""
        return "sqlite:///:memory:"


def get_settings() -> Settings:
    """获取 Settings 单例（可被测试 monkeypatch 覆盖）。"""
    return Settings()


__all__ = ["Settings", "get_settings"]
