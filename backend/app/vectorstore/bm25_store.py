"""面向中文电商场景的轻量 Okapi BM25 倒排索引。

设计要点：
1. 零重型第三方分词依赖：保留英文/数字/规格词（如 500ml、SPF50、2.4G、32cm、XL），
   中文抽取 unigram + bigram，并对文档结构前缀（商品/类目/描述/评价）做剥离，避免模板词污染打分；
2. 词项加权：双字词组与英文数字规格词权重高于单字，兼顾字面精确匹配与泛化召回；
3. 与 Chroma 集合签名自动同步缓存，严格遵守 kind 与 product_ids 范围契约（空列表绝不扩成全库）。
"""

from __future__ import annotations

from collections import Counter
import math
import re
from threading import Lock
from typing import Any

from app.vectorstore import chroma_store

# 剥离索引拼装时写入的固定字段标签，避免查询“商品”“评价”时全库误命中。
_TEMPLATE_PREFIX_RE = re.compile(r"(?:商品|类目|描述|晒图描述)\s*[:：]|(?<=；)评价|^评价")
# 匹配英文/数字/规格串（如 500ml、2.4G、SPF50、32cm、XL）或连续中文字符段。
_SEGMENT_RE = re.compile(r"[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*|[\u4e00-\u9fff]+")

# 常见中文功能词/虚词，剔除后减少 BM25 噪音。
_STOPWORDS = {
    "的",
    "了",
    "是",
    "在",
    "我",
    "有",
    "和",
    "就",
    "不",
    "人",
    "都",
    "一",
    "个",
    "上",
    "也",
    "很",
    "到",
    "说",
    "要",
    "去",
    "你",
    "会",
    "着",
    "没有",
    "看",
    "好",
    "自己",
    "这",
    "那",
    "什么",
    "怎么",
    "哪些",
    "哪个",
    "一下",
    "可以",
    "但是",
    "还是",
    "非常",
    "比较",
    "有点",
    "一些",
    "就是",
    "感觉",
    "东西",
    "商品",
    "产品",
    "评价",
    "评论",
    "类目",
    "描述",
    "图中",
    "展示",
}


def strip_template_labels(text: str) -> str:
    """移除 Chroma 索引拼装时的固定结构标签，仅保留真实业务文本。"""
    return _TEMPLATE_PREFIX_RE.sub(" ", text or "")


def tokenize(text: str, *, for_query: bool = False) -> list[str]:
    """将中英文电商文本切分为词项列表（保留规格词与中文 unigram/bigram）。"""
    cleaned = strip_template_labels(text)
    tokens: list[str] = []
    for seg in _SEGMENT_RE.findall(cleaned):
        if seg[0].isascii():
            word = seg.lower()
            if word and word not in _STOPWORDS:
                tokens.append(word)
        else:
            chars = [ch for ch in seg if ch not in _STOPWORDS]
            # 连续中文段抽取相邻双字词组（保留未去停用词前的自然词边界，跳过全停用词双字）。
            for i in range(len(seg) - 1):
                bg = seg[i : i + 2]
                if bg not in _STOPWORDS and not (
                    bg[0] in _STOPWORDS and bg[1] in _STOPWORDS
                ):
                    tokens.append(bg)
            # 保留非停用单字，确保单字查询与低频字召回不丢失。
            for ch in chars:
                tokens.append(ch)
    if not tokens and for_query:
        # 极端情况下查询词全在停用词里时，退回原始字符切分避免空查询。
        for seg in _SEGMENT_RE.findall(text or ""):
            if seg[0].isascii():
                tokens.append(seg.lower())
            else:
                tokens.extend(list(seg))
    return tokens


def _token_weight(token: str) -> float:
    """精准规格词/英数词与中文双字词组权重大于单字，提高精确匹配区分度。"""
    if token.isascii():
        return 1.8 if len(token) >= 2 else 1.0
    return 1.5 if len(token) >= 2 else 0.45


def _salient_query_terms(query_tokens: list[str]) -> set[str]:
    """抽取查询中的核心词项（优先双字词组与英数规格词），用于覆盖率计算。"""
    unique = set(query_tokens)
    multi = {t for t in unique if len(t) >= 2}
    return multi if multi else unique


class BM25Index:
    """内存 Okapi BM25 索引，支持 doc_type 与 product_ids 精确过滤。"""

    def __init__(
        self,
        documents: list[dict[str, Any]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self._docs: list[dict[str, Any]] = []
        self._doc_tf: list[Counter[str]] = []
        self._doc_len: list[int] = []
        self._df: Counter[str] = Counter()
        self._postings: dict[str, list[int]] = {}

        for doc in documents:
            meta = doc.get("metadata") or {}
            kind = meta.get("doc_type")
            business_id = meta.get("business_id")
            if kind not in {"product", "review"} or not isinstance(business_id, int):
                continue
            tokens = tokenize(doc.get("text") or "", for_query=False)
            tf = Counter(tokens)
            idx = len(self._docs)
            self._docs.append(
                {
                    "id": doc.get("id") or f"{kind}:{business_id}",
                    "text": doc.get("text") or "",
                    "metadata": dict(meta),
                    "doc_type": kind,
                    "business_id": int(business_id),
                    "product_id": int(meta.get("product_id") or business_id),
                }
            )
            self._doc_tf.append(tf)
            self._doc_len.append(len(tokens))
            for term in tf:
                self._df[term] += 1
                self._postings.setdefault(term, []).append(idx)

        self._n = len(self._docs)
        self._avgdl = (sum(self._doc_len) / self._n) if self._n > 0 else 0.0

    @property
    def size(self) -> int:
        return self._n

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        if df == 0 or self._n == 0:
            return 0.0
        return math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))

    def search(
        self,
        query: str,
        *,
        kind: str | None = None,
        top_k: int = 5,
        product_ids: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        if kind is not None and kind not in {"product", "review"}:
            raise ValueError("检索类型只支持商品和评价")
        if top_k <= 0:
            raise ValueError("候选条数必须大于 0")
        # 严格保留既有契约：空列表表示没有允许检索的商品，绝不扩成全库。
        if product_ids is not None and not product_ids:
            return []
        if self._n == 0 or self._avgdl <= 0:
            return []

        query_tokens = tokenize(query, for_query=True)
        if not query_tokens:
            return []
        query_tf = Counter(query_tokens)
        salient_terms = _salient_query_terms(query_tokens)
        allowed_pids = set(int(pid) for pid in product_ids) if product_ids is not None else None

        # 仅遍历倒排表命中的候选文档，避免全表扫描。
        candidate_indices: set[int] = set()
        for term in query_tf:
            for idx in self._postings.get(term, ()):
                candidate_indices.add(idx)

        scored: list[tuple[float, float, int]] = []
        for idx in candidate_indices:
            doc = self._docs[idx]
            if kind is not None and doc["doc_type"] != kind:
                continue
            if allowed_pids is not None and doc["product_id"] not in allowed_pids:
                continue

            tf_map = self._doc_tf[idx]
            dl = self._doc_len[idx]
            norm = 1.0 - self.b + self.b * (dl / self._avgdl)
            score = 0.0
            for term, q_count in query_tf.items():
                tf = tf_map.get(term, 0)
                if tf <= 0:
                    continue
                idf = self._idf(term)
                term_score = idf * ((tf * (self.k1 + 1.0)) / (tf + self.k1 * norm))
                score += term_score * _token_weight(term) * (1.0 + 0.2 * min(q_count - 1, 3))

            if score <= 0:
                continue

            matched_salient = sum(1 for t in salient_terms if t in tf_map)
            coverage = matched_salient / len(salient_terms) if salient_terms else 0.0
            scored.append((score, coverage, idx))

        scored.sort(key=lambda item: (-item[0], -item[1], self._docs[item[2]]["business_id"]))
        hits: list[dict[str, Any]] = []
        for raw_score, coverage, idx in scored[:top_k]:
            doc = self._docs[idx]
            meta = doc["metadata"]
            hits.append(
                {
                    "doc_id": doc["id"],
                    "id": doc["business_id"],
                    "doc_type": doc["doc_type"],
                    "product_id": doc["product_id"],
                    "bm25_score": round(raw_score, 4),
                    "token_coverage": round(coverage, 4),
                    "text": doc["text"],
                    "metadata": meta,
                    **{
                        key: meta[key]
                        for key in ("image_caption", "image_path", "image_sha256")
                        if key in meta
                    },
                }
            )
        return hits


_cache_lock = Lock()
_cached_signature: tuple[int, str, str] | None = None
_cached_index: BM25Index | None = None


def invalidate_cache() -> None:
    """在 Chroma 索引重建后清空内存 BM25 缓存。"""
    global _cached_signature, _cached_index
    with _cache_lock:
        _cached_signature = None
        _cached_index = None


def get_index() -> BM25Index:
    """懒加载并与当前有效 Chroma 集合版本保持同步。"""
    global _cached_signature, _cached_index
    signature = chroma_store.get_collection_signature()
    with _cache_lock:
        if _cached_index is not None and _cached_signature == signature:
            return _cached_index
    documents = chroma_store.load_all_documents()
    index = BM25Index(documents)
    with _cache_lock:
        _cached_signature = signature
        _cached_index = index
    return index


def search(
    query: str,
    kind: str | None = None,
    top_k: int = 5,
    product_ids: list[int] | None = None,
) -> list[dict[str, Any]]:
    return get_index().search(
        query, kind=kind, top_k=top_k, product_ids=product_ids
    )
