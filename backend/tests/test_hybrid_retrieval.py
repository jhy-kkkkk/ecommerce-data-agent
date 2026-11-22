"""双路混合检索（BM25 + Chroma Dense + RRF）自动化单元测试。"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services import hybrid_retrieval
from app.vectorstore import bm25_store, chroma_store


SAMPLE_DOCS = [
    {
        "id": "product:4",
        "text": "商品：保温杯 500ml；类目：家居；描述：不锈钢保温杯，保温 6 小时，杯盖可拆洗。",
        "metadata": {"doc_type": "product", "business_id": 4, "product_id": 4},
    },
    {
        "id": "product:9",
        "text": "商品：防晒霜 SPF50；类目：美妆；描述：清爽防晒乳，适合油皮，防水防汗。",
        "metadata": {"doc_type": "product", "business_id": 9, "product_id": 9},
    },
    {
        "id": "review:3",
        "text": "商品：轻云运动跑鞋；评价鞋底开胶了，穿了两周就这样，质量太差。",
        "metadata": {"doc_type": "review", "business_id": 3, "product_id": 1},
    },
    {
        "id": "review:12",
        "text": "商品：保温杯 500ml；评价收到时杯盖裂了，包装也有压痕。；晒图描述：黑色塑料杯盖侧面有一道严重裂缝，瓦楞纸箱有褶皱凹陷。",
        "metadata": {
            "doc_type": "review",
            "business_id": 12,
            "product_id": 4,
            "image_caption": "黑色塑料杯盖侧面有一道严重裂缝",
            "image_path": "/uploads/review_samples/package_scratch-demo.jpg",
            "image_sha256": "abc",
        },
    },
    {
        "id": "review:27",
        "text": "商品：不锈钢炒锅 32cm；评价手柄焊接处有毛刺，割手。",
        "metadata": {"doc_type": "review", "business_id": 27, "product_id": 12},
    },
]


class TestHybridRetrieval(unittest.TestCase):
    def test_tokenizer_preserves_specs_and_strips_templates(self) -> None:
        tokens = bm25_store.tokenize("商品：防晒霜 SPF50；描述：保温杯 500ml，2.4G 无线")
        self.assertIn("spf50", tokens)
        self.assertIn("500ml", tokens)
        self.assertIn("2.4g", tokens)
        self.assertIn("防晒", tokens)
        self.assertNotIn("商品", tokens)
        self.assertNotIn("描述", tokens)

    def test_bm25_spec_and_defect_search(self) -> None:
        index = bm25_store.BM25Index(SAMPLE_DOCS)
        prod_hits = index.search("SPF50 防晒", kind="product", top_k=3)
        self.assertTrue(prod_hits)
        self.assertEqual(prod_hits[0]["id"], 9)

        review_hits = index.search("手柄焊接毛刺割手", kind="review", top_k=3)
        self.assertTrue(review_hits)
        self.assertEqual(review_hits[0]["id"], 27)
        self.assertGreaterEqual(review_hits[0]["token_coverage"], 0.5)

    def test_bm25_product_ids_isolation(self) -> None:
        index = bm25_store.BM25Index(SAMPLE_DOCS)
        # 空列表严格返回空，绝不扩大为全库。
        self.assertEqual(index.search("开胶", kind="review", product_ids=[]), [])
        # 限定商品 ID=4 时不得召回商品 ID=1 的开胶评价。
        scoped = index.search("开胶", kind="review", product_ids=[4])
        self.assertEqual(scoped, [])
        scoped_hit = index.search("杯盖裂缝", kind="review", product_ids=[4])
        self.assertEqual(len(scoped_hit), 1)
        self.assertEqual(scoped_hit[0]["id"], 12)

    def test_rrf_fusion_boosts_dual_channel_and_preserves_metadata(self) -> None:
        dense_hits = [
            {"id": 3, "doc_type": "review", "score": 0.62, "doc_id": "review:3"},
            {"id": 12, "doc_type": "review", "score": 0.58, "doc_id": "review:12", "image_caption": "杯盖裂缝"},
        ]
        bm25_hits = [
            {"id": 12, "doc_type": "review", "bm25_score": 14.5, "token_coverage": 0.8, "doc_id": "review:12"},
            {"id": 27, "doc_type": "review", "bm25_score": 8.0, "token_coverage": 0.75, "doc_id": "review:27"},
        ]
        fused = hybrid_retrieval.rrf_fuse(dense_hits, bm25_hits, top_k=3, rrf_k=60)
        # review:12 在两路都命中，RRF 得分应高于单路命中的 review:3 和 review:27。
        self.assertEqual(fused[0]["id"], 12)
        self.assertEqual(fused[0]["recall_channels"], ["dense", "bm25"])
        self.assertGreater(fused[0]["score"], 0.58)
        self.assertEqual(fused[0]["image_caption"], "杯盖裂缝")
        # 仅 BM25 高覆盖命中的 review:27 应跨过 0.35 门槛进入有效证据候选。
        by_id = {item["id"]: item for item in fused}
        self.assertGreaterEqual(by_id[27]["score"], 0.35)

    def test_bm25_low_coverage_noise_filtered_below_threshold(self) -> None:
        # 仅单路 BM25 命中但核心词覆盖率极低时，校准分必须低于 0.35 门槛。
        bm25_noise = [
            {"id": 3, "doc_type": "review", "bm25_score": 2.0, "token_coverage": 0.2, "doc_id": "review:3"}
        ]
        fused = hybrid_retrieval.rrf_fuse([], bm25_noise, top_k=3)
        self.assertLess(fused[0]["score"], 0.35)

    def test_bm25_syncs_with_local_chroma_collection(self) -> None:
        # 验证 BM25 索引能直接从本地 Chroma 持久化集合同步 66 条真实记录并正常检索。
        bm25_store.invalidate_cache()
        index = bm25_store.get_index()
        self.assertEqual(index.size, chroma_store.count_documents())
        self.assertGreater(index.size, 0)
        hits = bm25_store.search("黑色杯盖裂缝 瓦楞纸箱", kind="review", top_k=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["id"], 12)

    def test_invalid_mode_raises(self) -> None:
        with self.assertRaises(ValueError):
            hybrid_retrieval.search_hybrid("开胶", "review", mode="unknown_mode")


if __name__ == "__main__":
    unittest.main(verbosity=2)
