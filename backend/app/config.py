from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent  # 后端项目的根路径


class Settings(BaseSettings):
    DATABASE_URL: str
    JWT_SECRET_KEY: str
    JWT_EXPIRE_HOURS: int = 24
    JWT_ALGORITHM: str = "HS256"
    LLM_BASE_URL: str = ""
    LLM_API_KEY: str = ""
    LLM_MODEL: str = ""
    LLM_TIMEOUT_SECONDS: float = 60.0  # 为一次模型请求设置 60 秒的网络等待超时。

    QUERY_DATABASE_URL: str = ""  # 与业务连接分开，只用于受限的模型查询。

    EMBEDDING_BASE_URL: str = ""
    EMBEDDING_API_KEY: str = ""
    EMBEDDING_MODEL: str = ""
    EMBEDDING_TIMEOUT_SECONDS: float = 15.0  # 限制网络等待，避免长时间无反馈。

    CHROMA_PERSIST_DIR: str = "data/chroma"
    CHROMA_COLLECTION: str = "ecom_texts"

    # 视觉模型独立配置，文本模型不必具备图片输入能力。
    VISION_BASE_URL: str = ""
    VISION_API_KEY: str = ""
    VISION_MODEL: str = ""
    VISION_TIMEOUT_SECONDS: float = 90.0

    # MCP 常驻会话池配置：复用 stdio 子进程会话并支持异常自动重连。
    MCP_ENABLE_POOL: bool = True
    MCP_POOL_SIZE: int = 2
    MCP_CALL_TIMEOUT_SECONDS: float = 120.0
    MCP_INIT_TIMEOUT_SECONDS: float = 30.0
    MCP_MAX_RECONNECT_ATTEMPTS: int = 1

    # 双路混合检索与 RRF 融合配置（支持 hybrid / dense / bm25 切换与消融对比）。
    RETRIEVAL_MODE: str = "hybrid"
    RETRIEVAL_RRF_K: int = 60
    RETRIEVAL_DENSE_WEIGHT: float = 1.0
    RETRIEVAL_BM25_WEIGHT: float = 1.0
    RETRIEVAL_RECALL_MULTIPLIER: int = 3

    # 可选外部 Rerank 接口配置；未配置时自动跳过，仅执行 RRF 融合排序。
    RERANK_BASE_URL: str = ""
    RERANK_API_KEY: str = ""
    RERANK_MODEL: str = ""
    RERANK_TIMEOUT_SECONDS: float = 15.0

    # LangGraph 持久化 Checkpointer 与单次确认幂等令牌配置。
    CHECKPOINT_BACKEND: str = "sqlite"  # sqlite（默认持久化） / memory（仅调试）
    CHECKPOINT_SQLITE_PATH: str = "data/checkpoints.sqlite3"
    CONFIRM_TOKEN_TTL_SECONDS: int = 86400

    # 热点字典与 Embedding 向量缓存配置（TTL + LRU）。
    CACHE_ENABLED: bool = True
    PRODUCT_NAMES_CACHE_TTL_SECONDS: float = 60.0
    EMBEDDING_CACHE_MAX_SIZE: int = 512
    EMBEDDING_CACHE_TTL_SECONDS: float = 3600.0

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env", env_file_encoding="utf-8"
    )


settings = Settings()
# 相对路径以 backend 为基准，避免从不同工作目录启动时读取不同索引。
CHROMA_DIR = BASE_DIR / settings.CHROMA_PERSIST_DIR
CHECKPOINT_DB_PATH = BASE_DIR / settings.CHECKPOINT_SQLITE_PATH
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100M


ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".webp",
    ".pdf",
    ".doc",
    ".docx",
    ".xls",
    ".xlsx",
    ".zip",
}
