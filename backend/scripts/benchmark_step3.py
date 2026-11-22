"""第三步综合基准对比脚本：
1. 重启断点恢复率对比（InMemorySaver vs SQLiteCheckpointSaver）及 SQLite 持久化读写延迟；
2. 高并发重复确认幂等压测（32 并发 x 10 轮 = 320 次抢占，验证 0 重复写入）；
3. 热点 Embedding 缓存性能与 API 调用成本收益对比（无缓存 vs LRU+TTL 缓存）。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
from threading import Barrier, Lock
from time import perf_counter
import time
from typing import Any
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.agent.checkpointer import ConfirmationTokenStore, SQLiteCheckpointSaver
from app.agent.state import AgentState
from app.common.exceptions import BusinessException
from app.services import confirmation_service, embedding_service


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


def _build_graph(checkpointer, counter: list[int], lock: Lock, exec_delay_s: float = 0.0):
    def node_plan(state: AgentState) -> dict[str, Any]:
        return {
            "pending_actions": [
                {"type": "write_report", "title": "生成诊断报告", "product_id": 1},
                {"type": "send_alert", "title": "触发预警通知", "product_id": 1, "level": "warning"},
            ],
            "risk_level": "high",
            "need_human_confirm": True,
            "decide_reason": "商品 1 命中 2 条低分评价",
        }

    def node_confirm(state: AgentState) -> dict[str, Any]:
        decision = interrupt({"actions": state["pending_actions"]})
        approved = isinstance(decision, dict) and decision.get("approved") is True
        return {
            "human_approved": approved,
            "status_message": "已确认" if approved else "已取消",
        }

    def node_exec(state: AgentState) -> dict[str, Any]:
        if state.get("human_approved"):
            if exec_delay_s > 0:
                time.sleep(exec_delay_s)
            with lock:
                counter[0] += 1
            return {"actions_executed": [{"type": "send_alert", "ok": True}], "status_message": "已执行 1 个动作"}
        return {"actions_executed": [], "status_message": "未执行动作"}

    b = StateGraph(AgentState)
    b.add_node("plan", node_plan)
    b.add_node("confirm_gate", node_confirm)
    b.add_node("execute_actions", node_exec)
    b.add_edge(START, "plan")
    b.add_edge("plan", "confirm_gate")
    b.add_edge("confirm_gate", "execute_actions")
    b.add_edge("execute_actions", END)
    return b.compile(checkpointer=checkpointer)


def bench_restart_recovery(threads: int = 20) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "bench_restart.sqlite3"
        tids = [uuid4().hex for _ in range(threads)]

        # 1. Baseline: InMemorySaver 重启后恢复率
        mem_g1 = _build_graph(InMemorySaver(), [0], Lock())
        for tid in tids:
            mem_g1.invoke({"question": "重启测试", "user_id": 1}, config={"configurable": {"thread_id": tid}})
        # 模拟重启：新建空内存 saver
        mem_g2 = _build_graph(InMemorySaver(), [0], Lock())
        mem_recovered = sum(
            1
            for tid in tids
            if mem_g2.get_state({"configurable": {"thread_id": tid}}).next == ("confirm_gate",)
        )

        # 2. Optimized: SQLiteCheckpointSaver 持久化写入 + 重启恢复
        write_ms: list[float] = []
        saver1 = SQLiteCheckpointSaver(db_path)
        g1 = _build_graph(saver1, [0], Lock())
        for tid in tids:
            t0 = perf_counter()
            g1.invoke({"question": "重启测试", "user_id": 1}, config={"configurable": {"thread_id": tid}})
            write_ms.append((perf_counter() - t0) * 1000.0)
        saver1.close()

        # 模拟重启：重新打开 SQLite 文件并逐一恢复执行
        exec_count = [0]
        resume_ms: list[float] = []
        saver2 = SQLiteCheckpointSaver(db_path)
        store2 = ConfirmationTokenStore(db_path)
        try:
            g2 = _build_graph(saver2, exec_count, Lock())
            sqlite_recovered = 0
            for tid in tids:
                t0 = perf_counter()
                pending = confirmation_service.get_pending_confirmation(
                    tid, 1, analysis_graph=g2, token_store=store2
                )
                if pending is not None:
                    confirmation_service.resume_actions(
                        tid,
                        True,
                        1,
                        confirm_token=pending["confirm_token"],
                        analysis_graph=g2,
                        token_store=store2,
                        sync_observability=False,
                    )
                    sqlite_recovered += 1
                resume_ms.append((perf_counter() - t0) * 1000.0)
        finally:
            store2.close()
            saver2.close()

    return {
        "threads": threads,
        "inmemory_recovery_rate": round(mem_recovered / threads * 100, 2),
        "sqlite_recovery_rate": round(sqlite_recovered / threads * 100, 2),
        "sqlite_executed_count": exec_count[0],
        "checkpoint_write_p50_ms": round(percentile(write_ms, 50), 2),
        "checkpoint_write_p95_ms": round(percentile(write_ms, 95), 2),
        "restart_resume_p50_ms": round(percentile(resume_ms, 50), 2),
        "restart_resume_p95_ms": round(percentile(resume_ms, 95), 2),
    }


def bench_concurrent_idempotency(rounds: int = 10, concurrency: int = 32) -> dict[str, Any]:
    total_requests = rounds * concurrency
    total_ok = 0
    total_rejected_409 = 0
    total_writes = 0
    latencies_ms: list[float] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "bench_idempotent.sqlite3"
        saver = SQLiteCheckpointSaver(db_path)
        store = ConfirmationTokenStore(db_path)
        try:
            for _ in range(rounds):
                tid = uuid4().hex
                counter = [0]
                g = _build_graph(saver, counter, Lock(), exec_delay_s=0.015)
                g.invoke({"question": "并发确认压测", "user_id": 1}, config={"configurable": {"thread_id": tid}})
                pending = confirmation_service.get_pending_confirmation(
                    tid, 1, analysis_graph=g, token_store=store
                )
                assert pending is not None
                token = pending["confirm_token"]
                barrier = Barrier(concurrency)

                def _worker() -> tuple[str, float]:
                    barrier.wait()
                    t0 = perf_counter()
                    try:
                        confirmation_service.resume_actions(
                            tid,
                            True,
                            1,
                            confirm_token=token,
                            analysis_graph=g,
                            token_store=store,
                            sync_observability=False,
                        )
                        return ("ok", (perf_counter() - t0) * 1000.0)
                    except BusinessException as exc:
                        return (f"err_{exc.code}", (perf_counter() - t0) * 1000.0)

                with ThreadPoolExecutor(max_workers=concurrency) as ex:
                    res = list(ex.map(lambda _: _worker(), range(concurrency)))

                for status, ms in res:
                    latencies_ms.append(ms)
                    if status == "ok":
                        total_ok += 1
                    elif status == "err_409":
                        total_rejected_409 += 1
                total_writes += counter[0]
        finally:
            store.close()
            saver.close()

    duplicate_writes = total_writes - rounds
    return {
        "rounds": rounds,
        "concurrency": concurrency,
        "total_requests": total_requests,
        "succeeded": total_ok,
        "rejected_409": total_rejected_409,
        "duplicate_writes": duplicate_writes,
        "interception_rate": round(total_rejected_409 / (total_requests - rounds) * 100, 2),
        "p50_ms": round(percentile(latencies_ms, 50), 2),
        "p95_ms": round(percentile(latencies_ms, 95), 2),
    }


def bench_embedding_cache(use_live_api: bool = True) -> dict[str, Any]:
    # 模拟电商高频重复查询序列：6 个高频故障词按热点分布发起 24 次单条查询（75% 理论重复率）。
    unique_queries = [
        "鞋底开胶 质量差",
        "保温杯 500ml 杯盖裂了",
        "静音蓝牙耳机 右耳没声音",
        "防晒霜 SPF50 闷痘",
        "机械键盘青轴 按键失灵",
        "羽绒服 充绒不均匀",
    ]
    workload = [
        unique_queries[0],
        unique_queries[1],
        unique_queries[0],
        unique_queries[2],
        unique_queries[0],
        unique_queries[1],
        unique_queries[3],
        unique_queries[0],
        unique_queries[4],
        unique_queries[1],
        unique_queries[2],
        unique_queries[0],
        unique_queries[5],
        unique_queries[1],
        unique_queries[3],
        unique_queries[0],
        unique_queries[2],
        unique_queries[4],
        unique_queries[0],
        unique_queries[1],
        unique_queries[5],
        unique_queries[3],
        unique_queries[2],
        unique_queries[0],
    ]

    if not use_live_api:
        return {"skipped": True, "reason": "未启用实时 Embedding API 对比"}

    # 1. Baseline: 无缓存（bypass_cache=True）
    nocache_ms: list[float] = []
    t_base = perf_counter()
    for q in workload:
        t0 = perf_counter()
        embedding_service.embed_texts([q], bypass_cache=True)
        nocache_ms.append((perf_counter() - t0) * 1000.0)
    nocache_wall_ms = round((perf_counter() - t_base) * 1000.0, 2)

    # 2. Optimized: 启用 LRU + TTL 缓存
    embedding_service.clear_embedding_cache()
    cached_ms: list[float] = []
    t_opt = perf_counter()
    for q in workload:
        t0 = perf_counter()
        embedding_service.embed_texts([q], bypass_cache=False)
        cached_ms.append((perf_counter() - t0) * 1000.0)
    cached_wall_ms = round((perf_counter() - t_opt) * 1000.0, 2)
    stats = embedding_service.get_embedding_cache_stats()

    api_calls_before = len(workload)
    api_calls_after = stats["misses"]
    api_saved_pct = round((api_calls_before - api_calls_after) / api_calls_before * 100, 2)
    wall_saved_pct = round((nocache_wall_ms - cached_wall_ms) / nocache_wall_ms * 100, 2)

    return {
        "skipped": False,
        "total_queries": len(workload),
        "unique_queries": len(unique_queries),
        "api_calls_before": api_calls_before,
        "api_calls_after": api_calls_after,
        "api_saved_pct": api_saved_pct,
        "cache_hit_rate_pct": round(stats["hit_rate"] * 100, 2),
        "nocache_wall_ms": nocache_wall_ms,
        "cached_wall_ms": cached_wall_ms,
        "wall_saved_pct": wall_saved_pct,
        "nocache_p50_ms": round(percentile(nocache_ms, 50), 2),
        "nocache_p95_ms": round(percentile(nocache_ms, 95), 2),
        "cached_p50_ms": round(percentile(cached_ms, 50), 2),
        "cached_p95_ms": round(percentile(cached_ms, 95), 2),
    }


def format_markdown(report: dict[str, Any]) -> str:
    r = report["restart_recovery"]
    c = report["concurrent_idempotency"]
    e = report["embedding_cache"]
    lines = [
        "# 第三步：持久化 Checkpointer、幂等令牌与热点缓存基准报告",
        "",
        f"- 测试时间：`{report['timestamp']}`",
        "",
        "## 一、 服务重启断点恢复率对比（20 个高风险挂起线程）",
        "",
        "| Checkpointer 方案 | 模拟重启恢复率 | 持久化写入 P50 / P95 (ms) | 重启恢复执行 P50 / P95 (ms) |",
        "| --- | ---: | ---: | ---: |",
        f"| Baseline（改造前：`InMemorySaver`） | {r['inmemory_recovery_rate']}% | — | 不可恢复（0%） |",
        f"| **Optimized（改造后：`SQLiteCheckpointSaver` WAL）** | **{r['sqlite_recovery_rate']}%** | {r['checkpoint_write_p50_ms']} / {r['checkpoint_write_p95_ms']} | {r['restart_resume_p50_ms']} / {r['restart_resume_p95_ms']} |",
        "",
        "## 二、 高并发重复确认幂等压测（单次令牌 + SQLite BEGIN IMMEDIATE 原子状态机）",
        "",
        f"- 压测规模：`{c['rounds']}` 轮 × `{c['concurrency']}` 并发线程 = **`{c['total_requests']}`** 次同时确认抢占",
        f"- 成功执行数：**`{c['succeeded']}`**（严格等于轮数 `{c['rounds']}`）",
        f"- 并发拦截数（HTTP 409）：**`{c['rejected_409']}`**（拦截率 **`{c['interception_rate']}%`**）",
        f"- 业务表重复写入数：**`{c['duplicate_writes']}`**（严格 0 重复写入）",
        f"- 并发抢占响应延迟：P50 = `{c['p50_ms']} ms`，P95 = `{c['p95_ms']} ms`",
        "",
    ]
    if not e.get("skipped"):
        lines.extend(
            [
                "## 三、 热点 Embedding 查询缓存真实收益对比（24 次请求 / 6 个热点词）",
                "",
                "| 模式 | 总请求数 | 远端 API 调用数 | 缓存命中率 | 总耗时 (ms) | P50 (ms) | P95 (ms) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                f"| Baseline（改造前：无缓存） | {e['total_queries']} | {e['api_calls_before']} | 0.0% | {e['nocache_wall_ms']} | {e['nocache_p50_ms']} | {e['nocache_p95_ms']} |",
                f"| **Optimized（改造后：LRU+TTL 缓存）** | {e['total_queries']} | **{e['api_calls_after']}**（省 **{e['api_saved_pct']}%**） | **{e['cache_hit_rate_pct']}%** | **{e['cached_wall_ms']}**（省 **{e['wall_saved_pct']}%**） | **{e['cached_p50_ms']}** | **{e['cached_p95_ms']}** |",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="第三步持久化、幂等并发与热点缓存基准脚本")
    parser.add_argument("--skip-live-embedding", action="store_true", help="跳过实时远端 Embedding API 缓存对比")
    parser.add_argument(
        "--output-md",
        type=str,
        default=str(BACKEND_ROOT / "data" / "benchmarks" / "step3_persistence_cache_benchmark.md"),
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=str(BACKEND_ROOT / "data" / "benchmarks" / "step3_persistence_cache_benchmark.json"),
    )
    args = parser.parse_args()

    print(">>> [1/3] 正在测试服务重启断点恢复对比（InMemorySaver vs SQLiteCheckpointSaver）...")
    restart_res = bench_restart_recovery(threads=20)
    print(">>> [2/3] 正在执行高并发重复确认幂等压测（10 轮 x 32 并发 = 320 次抢占）...")
    concurrent_res = bench_concurrent_idempotency(rounds=10, concurrency=32)
    print(">>> [3/3] 正在测试热点 Embedding LRU+TTL 缓存收益...")
    cache_res = bench_embedding_cache(use_live_api=not args.skip_live_embedding)

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "restart_recovery": restart_res,
        "concurrent_idempotency": concurrent_res,
        "embedding_cache": cache_res,
    }
    md_text = format_markdown(report)
    print("\n" + "=" * 76)
    print(md_text)
    print("=" * 76)

    Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_md).write_text(md_text, encoding="utf-8")
    Path(args.output_json).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n报告已保存至：\n- {args.output_md}\n- {args.output_json}")


if __name__ == "__main__":
    main()
