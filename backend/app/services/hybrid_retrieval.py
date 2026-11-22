"""双路混合检索（Chroma Dense 向量 + Okapi BM25 关键词）+ RRF 融合 + 可选 Rerank。

职责：
1. 支持三种模式切换：hybrid（默认双路融合）、dense（纯向量基线）、bm25（纯关键词基线），便于降级与消融实验；
2. 采用标准 RRF（Reciprocal Rank Fusion）融合双路候选并去重，同时保留可解释的通道来源与分项分数；
3. 对最终候选计算校准后的兼容性相关性 score（映射到 [0, 1]），无缝适配下游 MIN_SIMILARITY 阈值与防幻觉策略；
4. 预留可选外部 Rerank API 重排环节，未配置或调用失败时平滑回退到 RRF 排序。
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from app.config import settings
from app.services import embedding_service
from app.vectorstore import bm25_store, chroma_store

logger = logging.getLogger(__name__)
VALID_MODES = {"hybrid", "dense", "bm25"}


def _normalize_mode(mode: str | None) -> str:
    resolved = (mode or settings.RETRIEVAL_MODE or "hybrid").strip().lower()
    if resolved not in VALID_MODES:
        raise ValueError(f"不支持的检索模式：{resolved}，仅支持 hybrid / dense / bm25")
    return resolved


def _calibrate_similarity(
    *,
    dense_score: float | None,
    bm25_score: float | None,
    bm25_norm: float,
    token_coverage: float,
) -> float:
    """将单路或双路信号校准为 [0, 1] 相关性分，保持下游 MIN_SIMILARITY 阈值语义稳定。"""
    if dense_score is not None:
        base = max(0.0, min(1.0, float(dense_score)))
        # 双路共振时给予温和的置信增益（上限 +0.08），不把低相关性噪音硬抬过阈值。
        if bm25_score is not None and bm25_score > 0 and token_coverage >= 0.4:
            return round(min(1.0, base + 0.08 * bm25_norm * token_coverage), 4)
        return round(base, 4)

    # 仅 BM25 命中的候选：要求核心词覆盖率达到门槛才允许跨越 0.35 相关性底线。
    if bm25_score is None or bm25_score <= 0:
        return 0.0
    if token_coverage >= 0.45:
        return round(min(0.85, 0.35 + 0.50 * token_coverage * bm25_norm), 4)
    return round(min(0.32, 0.32 * token_coverage * bm25_norm), 4)


def rrf_fuse(
    dense_hits: list[dict[str, Any]],
    bm25_hits: list[dict[str, Any]],
    *,
    top_k: int = 5,
    rrf_k: int | None = None,
    dense_weight: float | None = None,
    bm25_weight: float | None = None,
) -> list[dict[str, Any]]:
    """对 Dense 与 BM25 两路候选执行 RRF 融合去重，返回排序后的统一候选列表。"""
    k = int(rrf_k if rrf_k is not None else settings.RETRIEVAL_RRF_K)
    w_dense = float(
        dense_weight if dense_weight is not None else settings.RETRIEVAL_DENSE_WEIGHT
    )
    w_bm25 = float(
        bm25_weight if bm25_weight is not None else settings.RETRIEVAL_BM25_WEIGHT
    )

    max_bm25 = max(
        (float(item.get("bm25_score") or 0.0) for item in bm25_hits), default=0.0
    )

    merged: dict[str, dict[str, Any]] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        doc_type = hit.get("doc_type") or (hit.get("metadata") or {}).get("doc_type") or ""
        doc_id = hit.get("doc_id") or hit.get("id")
        key = f"{doc_type}:{hit['id']}" if isinstance(hit.get("id"), int) else str(doc_id)
        dense_score = float(hit["score"])
        entry = merged.setdefault(
            key,
            {
                "id": int(hit["id"]) if isinstance(hit.get("id"), int) else int((hit.get("metadata") or {})["business_id"]),
                "doc_id": hit.get("doc_id") or key,
                "doc_type": doc_type,
                "text": hit.get("text", ""),
                "metadata": dict(hit.get("metadata") or {}),
                "dense_score": None,
                "dense_rank": None,
                "bm25_score": None,
                "bm25_rank": None,
                "token_coverage": 0.0,
                "rrf_score": 0.0,
                "recall_channels": [],
            },
        )
        entry["dense_score"] = round(dense_score, 4)
        entry["dense_rank"] = rank
        entry["rrf_score"] += w_dense / (k + rank)
        if "dense" not in entry["recall_channels"]:
            entry["recall_channels"].append("dense")
        # 保留晒图元数据（若存在）。
        for pic_key in ("image_caption", "image_path", "image_sha256"):
            if pic_key in hit and pic_key not in entry:
                entry[pic_key] = hit[pic_key]
        if hit.get("distance") is not None:
            entry["distance"] = float(hit["distance"])

    for rank, hit in enumerate(bm25_hits, start=1):
        doc_type = hit.get("doc_type") or (hit.get("metadata") or {}).get("doc_type") or ""
        doc_id = hit.get("doc_id") or f"{doc_type}:{hit['id']}"
        key = f"{doc_type}:{hit['id']}" if isinstance(hit.get("id"), int) else str(doc_id)
        bm25_score = float(hit.get("bm25_score") or 0.0)
        entry = merged.setdefault(
            key,
            {
                "id": int(hit["id"]),
                "doc_id": doc_id,
                "doc_type": doc_type,
                "text": hit.get("text", ""),
                "metadata": dict(hit.get("metadata") or {}),
                "dense_score": None,
                "dense_rank": None,
                "bm25_score": None,
                "bm25_rank": None,
                "token_coverage": 0.0,
                "rrf_score": 0.0,
                "recall_channels": [],
            },
        )
        entry["bm25_score"] = round(bm25_score, 4)
        entry["bm25_rank"] = rank
        entry["token_coverage"] = float(hit.get("token_coverage") or 0.0)
        entry["rrf_score"] += w_bm25 / (k + rank)
        if "bm25" not in entry["recall_channels"]:
            entry["recall_channels"].append("bm25")
        if not entry["text"] and hit.get("text"):
            entry["text"] = hit["text"]
        if not entry["metadata"] and hit.get("metadata"):
            entry["metadata"] = dict(hit["metadata"])
        for pic_key in ("image_caption", "image_path", "image_sha256"):
            if pic_key in hit and pic_key not in entry:
                entry[pic_key] = hit[pic_key]

    fused = list(merged.values())
    for item in fused:
        bm25_norm = (
            (float(item["bm25_score"]) / max_bm25)
            if (item["bm25_score"] is not None and max_bm25 > 0)
            else 0.0
        )
        item["rrf_score"] = round(item["rrf_score"], 6)
        item["score"] = _calibrate_similarity(
            dense_score=item["dense_score"],
            bm25_score=item["bm25_score"],
            bm25_norm=bm25_norm,
            token_coverage=item["token_coverage"],
        )

    fused.sort(
        key=lambda x: (
            -x["rrf_score"],
            -len(x["recall_channels"]),
            -(x["dense_score"] if x["dense_score"] is not None else -1.0),
            -(x["bm25_score"] if x["bm25_score"] is not None else -1.0),
            x["id"],
        )
    )
    return fused[:top_k]


def _maybe_rerank(
    query: str, candidates: list[dict[str, Any]], top_k: int
) -> list[dict[str, Any]]:
    """如已配置外部 Rerank API，则对融合候选重排；否则直接返回原序。"""
    if (
        not candidates
        or not settings.RERANK_BASE_URL
        or not settings.RERANK_API_KEY
        or not settings.RERANK_MODEL
    ):
        return candidates[:top_k]

    docs = [item.get("text") or "" for item in candidates]
    if not any(docs):
        return candidates[:top_k]

    try:
        url = settings.RERANK_BASE_URL.rstrip("/")
        if not url.endswith("/rerank"):
            url = f"{url}/rerank"
        response = httpx.post(
            url,
            headers={
                "Authorization": f"Bearer {settings.RERANK_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.RERANK_MODEL,
                "query": query,
                "documents": docs,
                "top_n": min(top_k, len(docs)),
            },
            timeout=settings.RERANK_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
        raw_results = payload.get("results") or (payload.get("output") or {}).get("results") or []
        reranked: list[dict[str, Any]] = []
        for row in raw_results:
            idx = row.get("index")
            if isinstance(idx, int) and 0 <= idx < len(candidates):
                item = dict(candidates[idx])
                if row.get("relevance_score") is not None:
                    item["rerank_score"] = round(float(row["relevance_score"]), 4)
                reranked.append(item)
        if reranked:
            return reranked[:top_k]
    except Exception:
        logger.warning("外部 Rerank 调用失败，已平滑回退到 RRF 融合排序", exc_info=True)
    return candidates[:top_k]


def search_hybrid(
    question: str,
    kind: str,
    *,
    top_k: int = 5,
    product_ids: list[int] | None = None,
    mode: str | None = None,
    query_vector: list[float] | None = None,
    bm25_index: bm25_store.BM25Index | None = None,
) -> list[dict[str, Any]]:
    """面向业务查询的统一检索入口（支持 hybrid / dense / bm25）。"""
    if kind not in {"product", "review"}:
        raise ValueError("检索类型只支持商品和评价")
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("检索问题不能为空")
    resolved_mode = _normalize_mode(mode)

    # 先校验索引完整性，缺失或模型配置变更时尽早报错。
    chroma_store.require_index()
    if product_ids is not None and not product_ids:
        return []

    recall_k = (
        max(top_k * max(1, int(settings.RETRIEVAL_RECALL_MULTIPLIER)), 15)
        if resolved_mode == "hybrid"
        else top_k
    )

    dense_hits: list[dict[str, Any]] = []
    if resolved_mode in ("hybrid", "dense"):
        vector = (
            query_vector
            if query_vector is not None
            else embedding_service.embed_texts([cleaned])[0]
        )
        raw_dense = chroma_store.search(vector, kind, recall_k, product_ids)
        for hit in raw_dense:
            dense_hits.append(
                {
                    **hit,
                    "doc_type": kind,
                    "doc_id": f"{kind}:{hit['id']}",
                }
            )

    bm25_hits: list[dict[str, Any]] = []
    if resolved_mode in ("hybrid", "bm25"):
        if bm25_index is not None:
            bm25_hits = bm25_index.search(
                cleaned, kind=kind, top_k=recall_k, product_ids=product_ids
            )
        else:
            bm25_hits = bm25_store.search(
                cleaned, kind=kind, top_k=recall_k, product_ids=product_ids
            )

    if resolved_mode == "dense":
        results = [
            {
                **hit,
                "retrieval_mode": "dense",
                "recall_channels": ["dense"],
                "dense_score": round(float(hit["score"]), 4),
                "bm25_score": None,
                "rrf_score": None,
            }
            for hit in dense_hits[:top_k]
        ]
        return results

    if resolved_mode == "bm25":
        fused = rrf_fuse([], bm25_hits, top_k=top_k)
        for item in fused:
            item["retrieval_mode"] = "bm25"
        return fused

    fused = rrf_fuse(dense_hits, bm25_hits, top_k=max(top_k, 10))
    reranked = _maybe_rerank(cleaned, fused, top_k=top_k)
    for item in reranked:
        item["retrieval_mode"] = "hybrid"
    return reranked[:top_k]


def search_hybrid_debug(
    question: str,
    *,
    top_k: int = 5,
    mode: str | None = None,
    query_vector: list[float] | None = None,
) -> list[dict[str, Any]]:
    """面向语义调试页面的混合检索（跨商品与评价混合召回，保留详细通道分）。"""
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("检索问题不能为空")
    resolved_mode = _normalize_mode(mode)
    chroma_store.require_index()
    recall_k = (
        max(top_k * max(1, int(settings.RETRIEVAL_RECALL_MULTIPLIER)), 15)
        if resolved_mode == "hybrid"
        else top_k
    )

    dense_hits: list[dict[str, Any]] = []
    if resolved_mode in ("hybrid", "dense"):
        vector = (
            query_vector
            if query_vector is not None
            else embedding_service.embed_texts([cleaned])[0]
        )
        for hit in chroma_store.search_debug(vector, min(recall_k, 20)):
            meta = hit["metadata"]
            dense_hits.append(
                {
                    "id": int(meta["business_id"]),
                    "doc_id": hit["id"],
                    "doc_type": meta["doc_type"],
                    "score": 1.0 - float(hit["distance"]),
                    "distance": float(hit["distance"]),
                    "text": hit["text"],
                    "metadata": meta,
                }
            )

    bm25_hits: list[dict[str, Any]] = []
    if resolved_mode in ("hybrid", "bm25"):
        bm25_hits = bm25_store.search(cleaned, kind=None, top_k=recall_k)

    if resolved_mode == "dense":
        return [
            {
                **hit,
                "retrieval_mode": "dense",
                "recall_channels": ["dense"],
                "dense_score": round(float(hit["score"]), 4),
                "bm25_score": None,
                "rrf_score": None,
            }
            for hit in dense_hits[:top_k]
        ]

    fused = rrf_fuse(
        dense_hits if resolved_mode == "hybrid" else [],
        bm25_hits,
        top_k=max(top_k, 10),
    )
    reranked = _maybe_rerank(cleaned, fused, top_k=top_k) if resolved_mode == "hybrid" else fused
    for item in reranked:
        item["retrieval_mode"] = resolved_mode
    return reranked[:top_k]
