"""MCP 客户端改造前后性能基准对比脚本。

同机、同环境、同参数对比：
1. Baseline（改造前）：每次工具调用新建 stdio 子进程冷启动（call_tool_oneshot）
2. Optimized（改造后）：常驻会话池复用（MCPClientPool）串行与并发模式

支持输出控制台摘要与 Markdown/JSON 报告，所有指标均为本机真实实测值。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter
from typing import Any, Callable

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.mcp_client.client import MCPClientPool, call_tool_oneshot


def percentile(values: list[float], pct: float) -> float:
    """线性插值计算百分位（单位 ms）。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def summarize(latencies_ms: list[float], wall_seconds: float) -> dict[str, Any]:
    count = len(latencies_ms)
    return {
        "samples": count,
        "wall_ms": round(wall_seconds * 1000, 2),
        "qps": round(count / wall_seconds, 2) if wall_seconds > 0 else 0.0,
        "mean_ms": round(statistics.mean(latencies_ms), 2) if count else 0.0,
        "min_ms": round(min(latencies_ms), 2) if count else 0.0,
        "p50_ms": round(percentile(latencies_ms, 50), 2),
        "p95_ms": round(percentile(latencies_ms, 95), 2),
        "p99_ms": round(percentile(latencies_ms, 99), 2),
        "max_ms": round(max(latencies_ms), 2) if count else 0.0,
    }


def run_serial(fn: Callable[[], Any], runs: int) -> dict[str, Any]:
    latencies: list[float] = []
    wall_start = perf_counter()
    for _ in range(runs):
        t0 = perf_counter()
        fn()
        latencies.append((perf_counter() - t0) * 1000.0)
    return summarize(latencies, perf_counter() - wall_start)


def run_concurrent(
    fn: Callable[[], Any], total_runs: int, concurrency: int
) -> dict[str, Any]:
    latencies: list[float] = []
    wall_start = perf_counter()

    def _one() -> float:
        t0 = perf_counter()
        fn()
        return (perf_counter() - t0) * 1000.0

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(_one) for _ in range(total_runs)]
        for fut in futures:
            latencies.append(fut.result())

    return summarize(latencies, perf_counter() - wall_start)


def calc_improvement(before_ms: float, after_ms: float) -> dict[str, Any]:
    if before_ms <= 0 or after_ms <= 0:
        return {"reduction_pct": 0.0, "speedup": 0.0}
    return {
        "reduction_pct": round((before_ms - after_ms) / before_ms * 100.0, 2),
        "speedup": round(before_ms / after_ms, 2),
    }


def benchmark_scenario(
    scenario_name: str,
    tool_name: str,
    arguments: dict[str, Any],
    oneshot_runs: int,
    pool_runs: int,
    pool_size: int,
    concurrency: int,
    concurrent_runs: int,
) -> dict[str, Any]:
    print(f"\n>>> 开始基准测试场景：{scenario_name}（tool={tool_name}）")

    # 1. Baseline：单次冷启动
    print(f"  [1/3] Baseline 单次冷启动串行测试（{oneshot_runs} 次）...")
    baseline_serial = run_serial(
        lambda: call_tool_oneshot(tool_name, arguments), oneshot_runs
    )

    # 2. Optimized：常驻会话池串行 + 并发
    pool = MCPClientPool(pool_size=pool_size)
    try:
        warmup_start = perf_counter()
        pool.warmup(pool_size)
        warmup_ms = round((perf_counter() - warmup_start) * 1000.0, 2)

        print(f"  [2/3] Optimized 常驻会话池串行测试（{pool_runs} 次，pool_size={pool_size}）...")
        pool_serial = run_serial(
            lambda: pool.call_tool(tool_name, arguments), pool_runs
        )

        print(
            f"  [3/3] Optimized 常驻会话池并发测试（总计 {concurrent_runs} 次，并发度={concurrency}，pool_size={pool_size}）..."
        )
        pool_concurrent = run_concurrent(
            lambda: pool.call_tool(tool_name, arguments),
            total_runs=concurrent_runs,
            concurrency=concurrency,
        )
        metrics = pool.get_metrics()
    finally:
        pool.shutdown()

    p50_diff = calc_improvement(baseline_serial["p50_ms"], pool_serial["p50_ms"])
    p95_diff = calc_improvement(baseline_serial["p95_ms"], pool_serial["p95_ms"])
    mean_diff = calc_improvement(baseline_serial["mean_ms"], pool_serial["mean_ms"])

    return {
        "scenario": scenario_name,
        "tool": tool_name,
        "arguments": arguments,
        "pool_size": pool_size,
        "concurrency": concurrency,
        "warmup_ms": warmup_ms,
        "baseline_serial": baseline_serial,
        "pool_serial": pool_serial,
        "pool_concurrent": pool_concurrent,
        "improvement_serial": {
            "p50": p50_diff,
            "p95": p95_diff,
            "mean": mean_diff,
        },
        "pool_metrics": metrics,
    }


def can_run_logs_tool(user_id: int) -> bool:
    try:
        res = call_tool_oneshot("query_logs_tool", {"user_id": user_id, "limit": 5}, timeout=8.0)
        return bool(res.get("ok"))
    except Exception:
        return False


def format_markdown(report: dict[str, Any]) -> str:
    env = report["environment"]
    lines = [
        "# MCP 常驻会话池性能基准测试报告",
        "",
        f"- 测试时间：`{report['timestamp']}`",
        f"- 运行环境：`{env['os']}` / Python `{env['python']}` / CPU `{env['cpu_count']}` 核",
        f"- 测试配置：Baseline 串行 `{env['oneshot_runs']}` 次，常驻池串行 `{env['pool_runs']}` 次，常驻池并发 `{env['concurrent_runs']}` 次（并发度 `{env['concurrency']}`，池大小 `{env['pool_size']}`）",
        "",
    ]
    for item in report["scenarios"]:
        b = item["baseline_serial"]
        ps = item["pool_serial"]
        pc = item["pool_concurrent"]
        imp = item["improvement_serial"]
        lines.extend(
            [
                f"## 场景：{item['scenario']}（`{item['tool']}`）",
                "",
                "| 模式 | 样本数 | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Max (ms) | 吞吐 (QPS) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                f"| Baseline（单次 stdio 冷启动） | {b['samples']} | {b['mean_ms']} | {b['p50_ms']} | {b['p95_ms']} | {b['p99_ms']} | {b['max_ms']} | {b['qps']} |",
                f"| Optimized（常驻会话池 · 串行） | {ps['samples']} | {ps['mean_ms']} | {ps['p50_ms']} | {ps['p95_ms']} | {ps['p99_ms']} | {ps['max_ms']} | {ps['qps']} |",
                f"| Optimized（常驻会话池 · {item['concurrency']}并发） | {pc['samples']} | {pc['mean_ms']} | {pc['p50_ms']} | {pc['p95_ms']} | {pc['p99_ms']} | {pc['max_ms']} | {pc['qps']} |",
                "",
                f"- **串行 P50 延迟**：`{b['p50_ms']} ms` → `{ps['p50_ms']} ms`（降低 **{imp['p50']['reduction_pct']}%**，加速 **{imp['p50']['speedup']}x**）",
                f"- **串行 P95 延迟**：`{b['p95_ms']} ms` → `{ps['p95_ms']} ms`（降低 **{imp['p95']['reduction_pct']}%**，加速 **{imp['p95']['speedup']}x**）",
                f"- **会话池指标**：预热耗时 `{item['warmup_ms']} ms`，连接复用率 `{item['pool_metrics']['reuse_rate'] * 100:.2f}%`，重连次数 `{item['pool_metrics']['reconnects']}`，失败次数 `{item['pool_metrics']['failed_calls']}`",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="MCP 常驻会话池性能基准对比脚本")
    parser.add_argument("--oneshot-runs", type=int, default=8, help="单次冷启动测试轮数")
    parser.add_argument("--pool-runs", type=int, default=30, help="常驻会话池串行测试轮数")
    parser.add_argument("--concurrent-runs", type=int, default=30, help="常驻会话池并发请求总数")
    parser.add_argument("--concurrency", type=int, default=4, help="并发线程数")
    parser.add_argument("--pool-size", type=int, default=2, help="常驻 MCP 会话槽位数")
    parser.add_argument("--user-id", type=int, default=1, help="query_logs_tool 测试用户 ID")
    parser.add_argument(
        "--mode",
        choices=["auto", "health", "logs"],
        default="auto",
        help="测试场景：health 仅测协议层；logs 仅测 MySQL 日志工具；auto 自动包含两者",
    )
    parser.add_argument(
        "--output-md",
        type=str,
        default=str(BACKEND_ROOT / "data" / "benchmarks" / "mcp_pool_benchmark.md"),
        help="Markdown 报告输出路径",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=str(BACKEND_ROOT / "data" / "benchmarks" / "mcp_pool_benchmark.json"),
        help="JSON 原始数据输出路径",
    )
    args = parser.parse_args()

    scenarios: list[dict[str, Any]] = []
    if args.mode in ("auto", "health"):
        scenarios.append(
            benchmark_scenario(
                scenario_name="MCP 通信与协议层开销（health_check_tool）",
                tool_name="health_check_tool",
                arguments={},
                oneshot_runs=args.oneshot_runs,
                pool_runs=args.pool_runs,
                pool_size=args.pool_size,
                concurrency=args.concurrency,
                concurrent_runs=args.concurrent_runs,
            )
        )

    if args.mode == "logs":
        scenarios.append(
            benchmark_scenario(
                scenario_name="真实业务工具端到端调用（query_logs_tool / MySQL）",
                tool_name="query_logs_tool",
                arguments={"user_id": args.user_id, "limit": 5},
                oneshot_runs=args.oneshot_runs,
                pool_runs=args.pool_runs,
                pool_size=args.pool_size,
                concurrency=args.concurrency,
                concurrent_runs=args.concurrent_runs,
            )
        )
    elif args.mode == "auto":
        print("\n>>> 检测本地 MySQL 连通性以决定是否追加 query_logs_tool 真实业务基准测试...")
        if can_run_logs_tool(args.user_id):
            scenarios.append(
                benchmark_scenario(
                    scenario_name="真实业务工具端到端调用（query_logs_tool / MySQL）",
                    tool_name="query_logs_tool",
                    arguments={"user_id": args.user_id, "limit": 5},
                    oneshot_runs=args.oneshot_runs,
                    pool_runs=args.pool_runs,
                    pool_size=args.pool_size,
                    concurrency=args.concurrency,
                    concurrent_runs=args.concurrent_runs,
                )
            )
        else:
            print("  [跳过] 当前环境无法连接本地 MySQL，已保留协议层基准结果。")

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "environment": {
            "os": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(),
            "cpu_count": os.cpu_count() if hasattr(os, "cpu_count") else 0,
            "oneshot_runs": args.oneshot_runs,
            "pool_runs": args.pool_runs,
            "concurrent_runs": args.concurrent_runs,
            "concurrency": args.concurrency,
            "pool_size": args.pool_size,
        },
        "scenarios": scenarios,
    }

    md_text = format_markdown(report)
    print("\n" + "=" * 72)
    print(md_text)
    print("=" * 72)

    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n报告已保存至：\n- {out_md}\n- {out_json}")


if __name__ == "__main__":
    main()
