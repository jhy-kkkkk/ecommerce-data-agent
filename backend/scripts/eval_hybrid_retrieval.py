"""双路混合检索消融实验脚本：Dense（原单路向量） vs BM25（单路关键词） vs Hybrid（双路 RRF 融合）。

说明：
1. 使用同一套真实评测集（40 条，覆盖精确规格、缺陷关键词、口语化同义语义、多模态晒图 4 大场景）；
2. 对所有查询预先批量计算一次真实 Embedding 向量并复用，保证三组实验在完全相同输入下公平对比；
3. 计算 Recall@1 / Recall@3 / Recall@5、MRR@5、跨过 0.35 业务阈值的有效 Recall@3 / Recall@5 以及检索耗时 P50/P95；
4. 自动落盘 Markdown 与 JSON 评测报告，便于复现与写入 README。
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import statistics
import sys
from time import perf_counter
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.agent.nodes import MIN_SIMILARITY
from app.services import embedding_service, hybrid_retrieval
from app.vectorstore import bm25_store, chroma_store

CATEGORY_LABELS = {
    "spec_exact": "精确规格/专有词",
    "defect_keyword": "缺陷关键词",
    "semantic_colloquial": "口语化同义语义",
    "multimodal_image": "多模态晒图细节",
    "short_code_hard": "极短规格/单术语（难例）",
    "multi_target_hard": "跨品多目标召回（难例）",
}


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    low, high = math.floor(rank), math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _eval_one_mode(
    cases: list[dict[str, Any]],
    vectors: dict[str, list[float]],
    mode: str,
    bm25_idx: bm25_store.BM25Index,
) -> dict[str, Any]:
    details: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    for case in cases:
        cid = case["id"]
        expected = set(case["expected_ids"])
        t0 = perf_counter()
        hits = hybrid_retrieval.search_hybrid(
            case["query"],
            case["kind"],
            top_k=5,
            mode=mode,
            query_vector=vectors.get(cid),
            bm25_index=bm25_idx,
        )
        elapsed_ms = (perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        ranked_ids = [item["id"] for item in hits]
        qualified_ids = [
            item["id"] for item in hits if float(item.get("score", 0.0)) >= MIN_SIMILARITY
        ]

        first_rank = next(
            (idx for idx, doc_id in enumerate(ranked_ids, start=1) if doc_id in expected),
            None,
        )
        mrr = (1.0 / first_rank) if first_rank is not None else 0.0
        # 按标准 IR 口径计算 Recall@K = |TopK ∩ Expected| / |Expected|（单目标时等价于 Hit@K）。
        denom = max(1, len(expected))
        rec1 = len(expected.intersection(ranked_ids[:1])) / denom
        rec3 = len(expected.intersection(ranked_ids[:3])) / denom
        rec5 = len(expected.intersection(ranked_ids[:5])) / denom
        q_rec3 = len(expected.intersection(qualified_ids[:3])) / denom
        q_rec5 = len(expected.intersection(qualified_ids[:5])) / denom

        details.append(
            {
                "id": cid,
                "category": case["category"],
                "kind": case["kind"],
                "query": case["query"],
                "expected_ids": case["expected_ids"],
                "top5_ids": ranked_ids,
                "qualified_ids": qualified_ids,
                "top1_score": hits[0]["score"] if hits else 0.0,
                "first_rank": first_rank,
                "mrr": round(mrr, 4),
                "hit1": rec1,
                "hit3": rec3,
                "hit5": rec5,
                "qualified_hit3": q_rec3,
                "qualified_hit5": q_rec5,
                "elapsed_ms": round(elapsed_ms, 2),
            }
        )

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {}
        return {
            "count": n,
            "recall_at_1": round(sum(r["hit1"] for r in rows) / n * 100, 2),
            "recall_at_3": round(sum(r["hit3"] for r in rows) / n * 100, 2),
            "recall_at_5": round(sum(r["hit5"] for r in rows) / n * 100, 2),
            "qualified_recall_at_3": round(sum(r["qualified_hit3"] for r in rows) / n * 100, 2),
            "qualified_recall_at_5": round(sum(r["qualified_hit5"] for r in rows) / n * 100, 2),
            "mrr_at_5": round(sum(r["mrr"] for r in rows) / n, 4),
        }

    by_category: dict[str, Any] = {}
    for cat in CATEGORY_LABELS:
        cat_rows = [r for r in details if r["category"] == cat]
        if cat_rows:
            by_category[cat] = _agg(cat_rows)

    return {
        "mode": mode,
        "overall": _agg(details),
        "by_category": by_category,
        "latency_ms": {
            "mean": round(statistics.mean(latencies_ms), 2),
            "p50": round(percentile(latencies_ms, 50), 2),
            "p95": round(percentile(latencies_ms, 95), 2),
        },
        "details": details,
    }


def _find_improved_cases(
    dense_res: dict[str, Any], hybrid_res: dict[str, Any]
) -> list[dict[str, Any]]:
    dense_map = {d["id"]: d for d in dense_res["details"]}
    improved = []
    for h in hybrid_res["details"]:
        d = dense_map[h["id"]]
        d_rank = d["first_rank"] or 99
        h_rank = h["first_rank"] or 99
        if (
            h_rank < d_rank
            or h["qualified_hit3"] > d["qualified_hit3"]
            or h["qualified_hit5"] > d["qualified_hit5"]
            or h["hit3"] > d["hit3"]
        ):
            improved.append(
                {
                    "id": h["id"],
                    "category": CATEGORY_LABELS.get(h["category"], h["category"]),
                    "query": h["query"],
                    "expected_ids": h["expected_ids"],
                    "dense_rank": d["first_rank"],
                    "hybrid_rank": h["first_rank"],
                    "dense_q_hit3": round(d["qualified_hit3"] * 100, 1),
                    "hybrid_q_hit3": round(h["qualified_hit3"] * 100, 1),
                    "dense_top1_score": d["top1_score"],
                    "hybrid_top1_score": h["top1_score"],
                }
            )
    return improved


def format_markdown(report: dict[str, Any]) -> str:
    modes = report["modes"]
    d = modes["dense"]["overall"]
    b = modes["bm25"]["overall"]
    h = modes["hybrid"]["overall"]

    lines = [
        "# 双路混合检索（BM25 + Chroma Dense + RRF）消融实验报告",
        "",
        f"- 评测时间：`{report['timestamp']}`",
        f"- 知识库规模：`{report['collection_size']}` 条真实业务文档（20 条商品 + 46 条评价，含 2 条多模态晒图描述）",
        f"- 评测集规模：`{report['eval_count']}` 条（标准 4 类 40 条 + 极短规格/单术语难例 15 条 + 跨品多目标难例 5 条）",
        f"- 业务过滤阈值：`MIN_SIMILARITY = {MIN_SIMILARITY}`，RRF 参数：`k = {report['rrf_k']}`",
        "",
        "## 一、 总体消融对比",
        "",
        "| 检索方案 | Recall@1 | Recall@3 | Recall@5 | 过阈值有效 Recall@3 | 过阈值有效 Recall@5 | MRR@5 | 本地检索 P50 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Dense（改造前：单路向量） | {d['recall_at_1']}% | {d['recall_at_3']}% | {d['recall_at_5']}% | {d['qualified_recall_at_3']}% | {d['qualified_recall_at_5']}% | {d['mrr_at_5']} | {modes['dense']['latency_ms']['p50']} |",
        f"| BM25（对照：单路关键词） | {b['recall_at_1']}% | {b['recall_at_3']}% | {b['recall_at_5']}% | {b['qualified_recall_at_3']}% | {b['qualified_recall_at_5']}% | {b['mrr_at_5']} | {modes['bm25']['latency_ms']['p50']} |",
        f"| **Hybrid（改造后：双路 RRF）** | **{h['recall_at_1']}%** | **{h['recall_at_3']}%** | **{h['recall_at_5']}%** | **{h['qualified_recall_at_3']}%** | **{h['qualified_recall_at_5']}%** | **{h['mrr_at_5']}** | **{modes['hybrid']['latency_ms']['p50']}** |",
        "",
        "## 二、 分场景消融对比（Recall@1 / Recall@3 / MRR@5）",
        "",
        "| 场景类别 | 题数 | Dense（R@1 / R@3 / MRR） | BM25（R@1 / R@3 / MRR） | Hybrid RRF（R@1 / R@3 / MRR） |",
        "| --- | ---: | --- | --- | --- |",
    ]
    for cat, label in CATEGORY_LABELS.items():
        dc = modes["dense"]["by_category"].get(cat, {})
        bc = modes["bm25"]["by_category"].get(cat, {})
        hc = modes["hybrid"]["by_category"].get(cat, {})
        if not dc:
            continue
        lines.append(
            f"| {label} | {dc['count']} | "
            f"{dc['recall_at_1']}% / {dc['recall_at_3']}% / {dc['mrr_at_5']} | "
            f"{bc['recall_at_1']}% / {bc['recall_at_3']}% / {bc['mrr_at_5']} | "
            f"**{hc['recall_at_1']}% / {hc['recall_at_3']}% / {hc['mrr_at_5']}** |"
        )

    improved = report.get("improved_cases", [])
    if improved:
        lines.extend(
            [
                "",
                "## 三、 相比原单路向量（Dense）获得排名或过阈值有效召回提升的典型案例",
                "",
                "| 编号 | 场景 | 查询问句 | 目标ID | Dense 排名 / 过阈值R@3 | Hybrid 排名 / 过阈值R@3 |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for item in improved:
            d_rank = item["dense_rank"] if item["dense_rank"] is not None else "未进Top5"
            h_rank = item["hybrid_rank"] if item["hybrid_rank"] is not None else "未进Top5"
            lines.append(
                f"| {item['id']} | {item['category']} | {item['query']} | {item['expected_ids']} | "
                f"#{d_rank} / {item['dense_q_hit3']}% | "
                f"**#{h_rank} / {item['hybrid_q_hit3']}%** |"
            )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="双路混合检索（BM25+Dense+RRF）消融实验脚本")
    parser.add_argument(
        "--eval-set",
        type=str,
        default=str(BACKEND_ROOT / "data" / "eval" / "retrieval_eval_set.json"),
    )
    parser.add_argument(
        "--output-md",
        type=str,
        default=str(BACKEND_ROOT / "data" / "benchmarks" / "hybrid_retrieval_eval.md"),
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=str(BACKEND_ROOT / "data" / "benchmarks" / "hybrid_retrieval_eval.json"),
    )
    parser.add_argument(
        "--vector-cache",
        type=str,
        default=str(BACKEND_ROOT / "data" / "eval" / "retrieval_eval_vectors.json"),
        help="查询向量缓存路径，命中缓存时不重复消耗 Embedding API",
    )
    parser.add_argument(
        "--batch-size", type=int, default=8, help="每次请求 Embedding API 的批量条数"
    )
    parser.add_argument(
        "--refresh-vectors", action="store_true", help="忽略本地向量缓存，强制重新请求 Embedding"
    )
    args = parser.parse_args()

    cases = json.loads(Path(args.eval_set).read_text(encoding="utf-8"))
    collection_size = chroma_store.count_documents()
    bm25_idx = bm25_store.get_index()

    print(f">>> 加载评测集 {len(cases)} 条，本地 Chroma 文档数 {collection_size}，BM25 文档数 {bm25_idx.size}")

    cache_path = Path(args.vector_cache)
    vectors: dict[str, list[float]] = {}
    if cache_path.is_file() and not args.refresh_vectors:
        vectors = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f">>> 读取本地查询向量缓存：{cache_path}（已有 {len(vectors)} 条）")

    missing_cases = [c for c in cases if c["id"] not in vectors]
    embed_ms = 0.0
    if missing_cases:
        print(f">>> 正在增量请求 {len(missing_cases)} 条真实 Embedding 向量（同批向量复用于 Dense 与 Hybrid 公平对比）...")
        batch_size = max(1, int(args.batch_size))
        embed_t0 = perf_counter()
        for start in range(0, len(missing_cases), batch_size):
            batch = missing_cases[start : start + batch_size]
            batch_vecs = embedding_service.embed_texts([c["query"] for c in batch])
            for case, vec in zip(batch, batch_vecs):
                vectors[case["id"]] = vec
        embed_ms = round((perf_counter() - embed_t0) * 1000.0, 2)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(vectors), encoding="utf-8")
        print(f">>> 增量 Embedding 完成并已缓存（耗时 {embed_ms} ms，平均 {round(embed_ms / len(missing_cases), 2)} ms/条）")

    results = {}
    for mode in ("dense", "bm25", "hybrid"):
        print(f">>> 正在评测模式：{mode} ...")
        results[mode] = _eval_one_mode(cases, vectors, mode, bm25_idx)

    improved = _find_improved_cases(results["dense"], results["hybrid"])
    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "collection_size": collection_size,
        "eval_count": len(cases),
        "rrf_k": hybrid_retrieval.settings.RETRIEVAL_RRF_K,
        "embedding_total_ms": embed_ms,
        "modes": results,
        "improved_cases": improved,
    }

    md_text = format_markdown(report)
    print("\n" + "=" * 76)
    print(md_text)
    print("=" * 76)

    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n消融报告已保存至：\n- {out_md}\n- {out_json}")


if __name__ == "__main__":
    main()
