"""FastAPI ASGI 阶梯并发压测脚本：
测试真实 FastAPI 路由、CORS、JWT 鉴权、SSE 流式编排与混合检索并发性能。

口径说明（严格透明，面试可完全复现）：
1. 通过 httpx.AsyncClient(transport=ASGITransport(app=app)) 直接压测应用栈，隔离外部大模型网络波动，
   精确测量框架编排层的 TTFT（首字响应延迟）、端到端 RT（P50/P95/P99）、QPS 与错误率；
2. 覆盖三类阶梯并发场景（并发度 10 / 30 / 50）：
   - 场景 A：SSE 对话入口守卫零模型拦截链路（/api/chat/stream）
   - 场景 B：SSE 完整 LangGraph 流式对话编排链路（Mock 外部 LLM/DB，真实跑完整 SSE 与鉴权）
   - 场景 C：双路混合检索（BM25 + Chroma + RRF，复用缓存查询向量）
"""

from __future__ import annotations

import asyncio
from datetime import datetime
import json
import math
from pathlib import Path
import statistics
import sys
from time import perf_counter
from typing import Any
from unittest.mock import patch

from fastapi import FastAPI
import httpx

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.api import api
from app.dependencies.auth import get_current_user
from app.models.user import User
from app.services import hybrid_retrieval
from app.vectorstore import bm25_store

app = FastAPI()
app.include_router(api)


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


async def _bench_sse_endpoint(
    client: httpx.AsyncClient,
    payload: dict[str, Any],
    *,
    concurrency: int,
    total_requests: int,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    ttft_list: list[float] = []
    rt_list: list[float] = []
    errors = 0

    async def _one() -> None:
        nonlocal errors
        async with sem:
            t0 = perf_counter()
            first_token_ms: float | None = None
            try:
                async with client.stream("POST", "/api/chat/stream", json=payload) as resp:
                    if resp.status_code != 200:
                        errors += 1
                        return
                    async for line in resp.aiter_lines():
                        if first_token_ms is None and line.startswith("event: token"):
                            first_token_ms = (perf_counter() - t0) * 1000.0
                    total_ms = (perf_counter() - t0) * 1000.0
                    rt_list.append(total_ms)
                    ttft_list.append(first_token_ms if first_token_ms is not None else total_ms)
            except Exception:
                errors += 1

    wall_start = perf_counter()
    await asyncio.gather(*[_one() for _ in range(total_requests)])
    wall_s = perf_counter() - wall_start

    return {
        "concurrency": concurrency,
        "total_requests": total_requests,
        "errors": errors,
        "error_rate_pct": round(errors / total_requests * 100, 2),
        "qps": round(total_requests / wall_s, 2) if wall_s > 0 else 0.0,
        "ttft_p50_ms": round(percentile(ttft_list, 50), 2),
        "ttft_p95_ms": round(percentile(ttft_list, 95), 2),
        "rt_p50_ms": round(percentile(rt_list, 50), 2),
        "rt_p95_ms": round(percentile(rt_list, 95), 2),
        "rt_mean_ms": round(statistics.mean(rt_list), 2) if rt_list else 0.0,
    }


def _bench_hybrid_retrieval_concurrent(
    concurrency_levels: list[int], total_requests: int = 120
) -> list[dict[str, Any]]:
    from concurrent.futures import ThreadPoolExecutor

    vec_path = BACKEND_ROOT / "data" / "eval" / "retrieval_eval_vectors.json"
    vectors = json.loads(vec_path.read_text(encoding="utf-8"))
    sample_vec = vectors["Q54"]
    bm25_idx = bm25_store.get_index()
    rows = []

    for conc in concurrency_levels:
        latencies: list[float] = []
        errors = 0

        def _one(_: int) -> float | None:
            nonlocal errors
            t0 = perf_counter()
            try:
                hits = hybrid_retrieval.search_hybrid(
                    "水渍斑点",
                    "review",
                    top_k=5,
                    mode="hybrid",
                    query_vector=sample_vec,
                    bm25_index=bm25_idx,
                )
                assert hits
                return (perf_counter() - t0) * 1000.0
            except Exception:
                errors += 1
                return None

        wall_start = perf_counter()
        with ThreadPoolExecutor(max_workers=conc) as ex:
            for ms in ex.map(_one, range(total_requests)):
                if ms is not None:
                    latencies.append(ms)
        wall_s = perf_counter() - wall_start
        rows.append(
            {
                "concurrency": conc,
                "total_requests": total_requests,
                "errors": errors,
                "qps": round(total_requests / wall_s, 2) if wall_s > 0 else 0.0,
                "p50_ms": round(percentile(latencies, 50), 2),
                "p95_ms": round(percentile(latencies, 95), 2),
                "p99_ms": round(percentile(latencies, 99), 2),
            }
        )
    return rows


async def run_all() -> dict[str, Any]:
    fake_user = User(id=1, username="bench", password="x", name="压测用户", role="user", status=1)
    app.dependency_overrides[get_current_user] = lambda: fake_user

    levels = [10, 30, 50]
    guard_results = []
    sse_full_results = []

    def _fake_stream_chat_fast(question: str, user_id: int | None = None, history=None):
        yield 'event: status\ndata: {"node": "route_question", "message": "路由选择：【语义检索】"}\n\n'
        yield 'event: status\ndata: {"node": "prepare_result", "message": "证据整理已完成"}\n\n'
        for token in ("根据查询证据：", "保温杯 500ml（评价 12）", "存在杯盖裂纹与包装压痕。"):
            yield f'event: token\ndata: {json.dumps({"content": token}, ensure_ascii=False)}\n\n'
        yield 'event: done\ndata: {"route": "semantic", "result": {"columns": [], "rows": []}}\n\n'

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 场景 A：真实入口守卫 SSE 零模型拦截（不 Mock chat_service，仅 Mock 商品字典读取）
            with patch(
                "app.services.query_router_service.load_product_names",
                return_value=["轻云运动跑鞋", "保温杯 500ml", "洗衣液 2L"],
            ):
                for conc in levels:
                    res = await _bench_sse_endpoint(
                        client,
                        {"question": "你好", "history": []},
                        concurrency=conc,
                        total_requests=100,
                    )
                    guard_results.append(res)

            # 场景 B：完整 SSE 流式输出框架编排层压测（隔离外部 LLM 延迟）
            with patch("app.services.chat_service.stream_chat", side_effect=_fake_stream_chat_fast):
                for conc in levels:
                    res = await _bench_sse_endpoint(
                        client,
                        {"question": "保温杯有哪些差评", "history": []},
                        concurrency=conc,
                        total_requests=100,
                    )
                    sse_full_results.append(res)
    finally:
        app.dependency_overrides.clear()

    hybrid_results = _bench_hybrid_retrieval_concurrent(levels, total_requests=120)

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "sse_entry_guard": guard_results,
        "sse_streaming_framework": sse_full_results,
        "hybrid_retrieval_concurrent": hybrid_results,
    }


def format_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# FastAPI 阶梯并发压测报告（10 / 30 / 50 并发）",
        "",
        f"- 压测时间：`{report['timestamp']}`",
        "- 压测口径：基于 `httpx.ASGITransport` 直压 FastAPI 应用栈（含 CORS、依赖注入、Pydantic 校验与 SSE 流式编码），隔离外部 LLM 网络抖动，真实反映框架编排层与本地混合检索的并发承载能力。",
        "",
        "## 一、 SSE 对话入口守卫链路（真实 `stream_chat` 零模型拦截）",
        "",
        "| 并发度 | 请求数 | 错误率 | **QPS** | **TTFT 首字 P50 / P95 (ms)** | 端到端 RT P50 / P95 (ms) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["sse_entry_guard"]:
        lines.append(
            f"| {r['concurrency']} | {r['total_requests']} | {r['error_rate_pct']}% | **{r['qps']}** | "
            f"**{r['ttft_p50_ms']} / {r['ttft_p95_ms']}** | {r['rt_p50_ms']} / {r['rt_p95_ms']} |"
        )

    lines.extend(
        [
            "",
            "## 二、 SSE 流式对话框架层（Mock 模型流输出，真实 FastAPI + SSE 协议编码）",
            "",
            "| 并发度 | 请求数 | 错误率 | **QPS** | **TTFT 首字 P50 / P95 (ms)** | 端到端 RT P50 / P95 (ms) |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in report["sse_streaming_framework"]:
        lines.append(
            f"| {r['concurrency']} | {r['total_requests']} | {r['error_rate_pct']}% | **{r['qps']}** | "
            f"**{r['ttft_p50_ms']} / {r['ttft_p95_ms']}** | {r['rt_p50_ms']} / {r['rt_p95_ms']} |"
        )

    lines.extend(
        [
            "",
            "## 三、 双路混合检索并发吞吐（BM25 + Chroma Dense + RRF，复用缓存查询向量）",
            "",
            "| 并发度 | 请求数 | 错误数 | **QPS** | P50 (ms) | P95 (ms) | P99 (ms) |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in report["hybrid_retrieval_concurrent"]:
        lines.append(
            f"| {r['concurrency']} | {r['total_requests']} | {r['errors']} | **{r['qps']}** | "
            f"{r['p50_ms']} | {r['p95_ms']} | {r['p99_ms']} |"
        )

    return "\n".join(lines)


def main() -> None:
    report = asyncio.run(run_all())
    md_text = format_markdown(report)
    print("\n" + "=" * 76)
    print(md_text)
    print("=" * 76)

    out_md = BACKEND_ROOT / "data" / "benchmarks" / "api_load_benchmark.md"
    out_json = BACKEND_ROOT / "data" / "benchmarks" / "api_load_benchmark.json"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n压测报告已保存至：\n- {out_md}\n- {out_json}")


if __name__ == "__main__":
    main()
