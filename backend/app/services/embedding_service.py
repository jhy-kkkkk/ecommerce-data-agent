"""文本向量化服务：支持按模型空间隔离的 LRU + TTL 热点缓存，减少重复外部 Embedding API 调用。"""

from __future__ import annotations

import logging
from typing import Any

from openai import OpenAI

from app.config import settings
from app.utils.cache import TTLLRUCache

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

_embedding_cache: TTLLRUCache[list[float]] = TTLLRUCache(
    name="embedding_vectors",
    max_size=settings.EMBEDDING_CACHE_MAX_SIZE,
    ttl_seconds=settings.EMBEDDING_CACHE_TTL_SECONDS,
)


def _cache_key(text: str) -> str:
    # 绑定服务地址与模型名，避免切换 Embedding 模型后误读旧向量空间。
    return f"{settings.EMBEDDING_BASE_URL.rstrip('/')}|{settings.EMBEDDING_MODEL}|{text}"


def get_embedding_cache_stats() -> dict[str, Any]:
    return _embedding_cache.get_stats()


def clear_embedding_cache() -> None:
    _embedding_cache.clear()
    _embedding_cache.reset_stats()


def embed_texts(
    texts: list[str], *, bypass_cache: bool = False
) -> list[list[float]]:
    """接收文本列表，返回同顺序的向量列表；批量调用时仅对未命中缓存的文本请求远端模型。"""
    if not texts or any(not value.strip() for value in texts):
        raise ValueError("向量输入不能为空")
    if not all(
        (
            settings.EMBEDDING_BASE_URL,
            settings.EMBEDDING_API_KEY,
            settings.EMBEDDING_MODEL,
        )
    ):
        raise ValueError("请配置向量模型的BaseURL、Model和APIKey")
    if settings.EMBEDDING_TIMEOUT_SECONDS <= 0:
        raise ValueError("向量请求的超时时间必须大于 0")

    use_cache = settings.CACHE_ENABLED and not bypass_cache
    result_vectors: list[list[float] | None] = [None] * len(texts)
    missing_indices: list[int] = []
    missing_texts: list[str] = []

    if use_cache:
        for idx, text in enumerate(texts):
            hit, cached_vec = _embedding_cache.get(_cache_key(text))
            if hit and cached_vec is not None:
                result_vectors[idx] = list(cached_vec)
            else:
                missing_indices.append(idx)
                missing_texts.append(text)
    else:
        missing_indices = list(range(len(texts)))
        missing_texts = list(texts)

    if missing_texts:
        # 批内同文本去重，避免同一批里重复文本多次计费。
        unique_texts: list[str] = []
        text_to_unique_idx: dict[str, int] = {}
        for text in missing_texts:
            if text not in text_to_unique_idx:
                text_to_unique_idx[text] = len(unique_texts)
                unique_texts.append(text)

        with OpenAI(
            base_url=settings.EMBEDDING_BASE_URL,
            api_key=settings.EMBEDDING_API_KEY,
            timeout=settings.EMBEDDING_TIMEOUT_SECONDS,
            max_retries=0,
        ) as client:
            response = client.embeddings.create(
                model=settings.EMBEDDING_MODEL,
                input=unique_texts,
                encoding_format="float",
            )
        items = sorted(response.data, key=lambda item: item.index)
        if [item.index for item in items] != list(range(len(unique_texts))):
            raise ValueError("向量服务返回的数量或者位置不正确")
        fetched = [item.embedding for item in items]
        if not fetched[0] or any(len(v) != len(fetched[0]) for v in fetched):
            raise ValueError("向量服务返回的向量维度不一致")

        if use_cache:
            for text, vec in zip(unique_texts, fetched):
                _embedding_cache.set(
                    _cache_key(text),
                    list(vec),
                    ttl_seconds=settings.EMBEDDING_CACHE_TTL_SECONDS,
                )

        for orig_idx, text in zip(missing_indices, missing_texts):
            result_vectors[orig_idx] = list(fetched[text_to_unique_idx[text]])

    final_vectors = [vec for vec in result_vectors if vec is not None]
    if len(final_vectors) != len(texts):
        raise ValueError("向量结果组装不完整")
    logger.info(
        "文本转向量完成：总计 %d 条（缓存命中 %d 条，远端请求 %d 条）",
        len(texts),
        len(texts) - len(missing_texts),
        len(missing_texts),
    )
    return final_vectors
