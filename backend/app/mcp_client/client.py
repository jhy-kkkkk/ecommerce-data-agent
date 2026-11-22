"""MCP 客户端：提供常驻 stdio 会话池复用、异常自动重连与优雅回收。

设计要点：
1. 独立后台事件循环线程 + 固定上限的 Async Actor Worker 槽位，供同步 LangGraph 节点安全并发调用；
2. 每个 Worker 在同一 asyncio Task 内持有 stdio_client 与 ClientSession 的完整上下文，满足 anyio CancelScope 约束；
3. 按需建连、常驻复用：空闲槽位首次收到请求时建连并保持活跃，避免每次工具调用重复冷启动 Python 子进程；
4. 故障分级处理：工具业务错误（isError）直接返回且保留健康会话；传输断连/子进程崩溃/超时自动销毁旧会话、重连并按策略重试；
5. 保留单次冷启动调用（call_tool_oneshot）与配置开关（MCP_ENABLE_POOL），便于降级与性能基准对比。
"""

from __future__ import annotations

import asyncio
import atexit
from concurrent.futures import Future, TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import sys
import threading
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.config import settings
from app.services import nl2sql_service

logger = logging.getLogger(__name__)
BACKEND_ROOT = Path(__file__).resolve().parents[2]
CALL_TIMEOUT_SECONDS = settings.MCP_CALL_TIMEOUT_SECONDS
TOOLS = {
    "query_mysql_tool",
    "query_chroma_tool",
    "query_logs_tool",
    "health_check_tool",
}


class _ToolBusinessError(ValueError):
    """工具已正常通信返回，但结果标记失败或格式无效（会话本身仍健康）。"""


@dataclass
class _ToolRequest:
    name: str
    arguments: dict[str, Any]
    timeout: float
    future: Future
    attempt: int = 0
    is_warmup: bool = False


class _StopSignal:
    """通知 Worker 优雅退出并回收子进程的哨兵对象。"""


_STOP = _StopSignal()


def server_params() -> StdioServerParameters:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(BACKEND_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_server.server"],
        cwd=str(BACKEND_ROOT),
        env=env,
    )


def parse_result(result) -> dict[str, Any]:
    # 协议错误没有正常业务结构，先判断错误标记，不能直接读取 rows。
    if result.isError:
        details = "\n".join(
            item.text
            for item in (result.content or [])
            if getattr(item, "type", None) == "text"
        )
        logger.error(
            "MCP返回失败：isError=%s，structuredContent=%r，文本=%s",
            getattr(result, "isError", None),
            getattr(result, "structuredContent", None),
            details,
        )
        raise _ToolBusinessError("MCP工具执行失败，请检查后端日志")
    data = result.structuredContent
    # 对没有结构化内容的兼容响应，只接受能解析为 JSON 对象的文本块。
    if not isinstance(data, dict):
        texts = [
            block.text
            for block in result.content
            if getattr(block, "type", "") == "text"
        ]
        try:
            data = json.loads("\n".join(texts))
        except Exception as exc:
            raise _ToolBusinessError("MCP工具返回结构不正确") from exc
    if not isinstance(data, dict) or not isinstance(data.get("ok"), bool):
        raise _ToolBusinessError("MCP工具返回结构不正确")
    return data


async def _call_async_oneshot(
    name: str, arguments: dict[str, Any], timeout: float
) -> dict[str, Any]:
    """原始单次冷启动调用：每次新建子进程、握手、执行并销毁。"""
    async with asyncio.timeout(timeout):
        async with stdio_client(server_params()) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(name, arguments)
                return parse_result(result)


def call_tool_oneshot(
    name: str,
    arguments: dict[str, Any],
    timeout: float | None = None,
) -> dict[str, Any]:
    """显式执行单次冷启动 MCP 调用（用于降级或改造前后基准测试对比）。"""
    if name not in TOOLS:
        raise ValueError("不支持的MCP工具")
    effective_timeout = (
        timeout if timeout is not None else settings.MCP_CALL_TIMEOUT_SECONDS
    )
    logger.info("MCP单次冷启动调用 %s", name)
    try:
        return asyncio.run(_call_async_oneshot(name, arguments, effective_timeout))
    except Exception as exc:
        logger.exception("MCP单次调用失败 tool=%s", name)
        raise ValueError("MCP工具调用失败，请检查解释器、配置与后端日志") from exc


class MCPClientPool:
    """线程安全的常驻 MCP stdio 会话池，支持连接复用、异常重连与优雅关闭。"""

    def __init__(
        self,
        pool_size: int | None = None,
        call_timeout: float | None = None,
        init_timeout: float | None = None,
        max_reconnect_attempts: int | None = None,
    ) -> None:
        raw_size = pool_size if pool_size is not None else settings.MCP_POOL_SIZE
        self.pool_size = max(1, min(int(raw_size), 8))
        self.call_timeout = float(
            call_timeout
            if call_timeout is not None
            else settings.MCP_CALL_TIMEOUT_SECONDS
        )
        self.init_timeout = float(
            init_timeout
            if init_timeout is not None
            else settings.MCP_INIT_TIMEOUT_SECONDS
        )
        self.max_reconnect_attempts = max(
            0,
            int(
                max_reconnect_attempts
                if max_reconnect_attempts is not None
                else settings.MCP_MAX_RECONNECT_ATTEMPTS
            ),
        )

        self._lock = threading.Lock()
        self._metrics_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._queue: asyncio.Queue[_ToolRequest | _StopSignal] | None = None
        self._workers: list[asyncio.Task[Any]] = []
        self._running = False

        # 运行可观测指标
        self._total_calls = 0
        self._reused_calls = 0
        self._cold_starts = 0
        self._reconnects = 0
        self._failed_calls = 0
        self._active_sessions = 0

    def _inc_metric(self, attr: str, delta: int = 1) -> None:
        with self._metrics_lock:
            setattr(self, attr, getattr(self, attr) + delta)

    def _ensure_started(self) -> None:
        with self._lock:
            if self._running and self._loop is not None and self._thread is not None:
                if self._thread.is_alive():
                    return

            ready_event = threading.Event()
            startup_error: list[BaseException] = []

            def _run_loop() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    self._loop = loop
                    self._queue = asyncio.Queue()
                    self._workers = [
                        loop.create_task(
                            self._worker_main(worker_id),
                            name=f"mcp-worker-{worker_id}",
                        )
                        for worker_id in range(self.pool_size)
                    ]
                    self._running = True
                    ready_event.set()
                    loop.run_forever()
                except BaseException as exc:
                    startup_error.append(exc)
                    ready_event.set()
                finally:
                    try:
                        pending = [
                            t for t in asyncio.all_tasks(loop) if not t.done()
                        ]
                        for task in pending:
                            task.cancel()
                        if pending:
                            loop.run_until_complete(
                                asyncio.gather(*pending, return_exceptions=True)
                            )
                        loop.run_until_complete(loop.shutdown_asyncgens())
                    except Exception:
                        logger.debug("MCP事件循环退出清理时出现非致命异常", exc_info=True)
                    finally:
                        loop.close()
                        self._running = False

            thread = threading.Thread(
                target=_run_loop, name="mcp-client-pool-loop", daemon=True
            )
            self._thread = thread
            thread.start()
            ready_event.wait(timeout=10.0)
            if startup_error:
                raise RuntimeError("MCP 会话池事件循环启动失败") from startup_error[0]
            if not self._running:
                raise RuntimeError("MCP 会话池启动超时")

    async def _worker_main(self, worker_id: int) -> None:
        """单个常驻 Worker：在固定 Task 内管理子进程会话的建连、复用、重连与清理。"""
        assert self._queue is not None
        pending_req: _ToolRequest | None = None

        while True:
            # 1. 若无待重试请求，阻塞等待队列中的下一个请求或退出信号。
            if pending_req is None:
                item = await self._queue.get()
                if isinstance(item, _StopSignal):
                    return
                pending_req = item

            # 2. 在当前 Task 内建立常驻 stdio 会话并进入复用循环。
            reconnecting_after_break = False
            try:
                async with stdio_client(server_params()) as (read, write):
                    async with ClientSession(read, write) as session:
                        async with asyncio.timeout(self.init_timeout):
                            await session.initialize()
                        self._inc_metric("_cold_starts", 1)
                        self._inc_metric("_active_sessions", 1)
                        session_used = False
                        logger.info(
                            "MCP Worker-%d 常驻会话已建立（池大小=%d）",
                            worker_id,
                            self.pool_size,
                        )
                        try:
                            while True:
                                if pending_req is None:
                                    item = await self._queue.get()
                                    if isinstance(item, _StopSignal):
                                        return
                                    req = item
                                else:
                                    req = pending_req
                                    pending_req = None

                                is_reused = session_used and req.attempt == 0
                                try:
                                    async with asyncio.timeout(req.timeout):
                                        raw_result = await session.call_tool(
                                            req.name, req.arguments
                                        )
                                    parsed = parse_result(raw_result)
                                    session_used = True
                                    if not req.is_warmup and is_reused:
                                        self._inc_metric("_reused_calls", 1)
                                    if not req.future.done():
                                        req.future.set_result(parsed)
                                except _ToolBusinessError as exc:
                                    # 业务错误不影响常驻会话健康状态，直接返回给调用方。
                                    session_used = True
                                    if not req.is_warmup and is_reused:
                                        self._inc_metric("_reused_calls", 1)
                                    if not req.future.done():
                                        req.future.set_exception(exc)
                                except asyncio.CancelledError:
                                    if not req.future.done():
                                        req.future.set_exception(
                                            RuntimeError("MCP 会话池已关闭")
                                        )
                                    raise
                                except Exception as exc:
                                    # 传输断连/子进程异常/超时：跳出上下文销毁旧会话，并按策略重连重试。
                                    logger.warning(
                                        "MCP Worker-%d 会话异常，准备销毁并重连：tool=%s attempt=%d err=%s(%r)",
                                        worker_id,
                                        req.name,
                                        req.attempt,
                                        type(exc).__name__,
                                        exc,
                                    )
                                    if req.attempt < self.max_reconnect_attempts:
                                        req.attempt += 1
                                        self._inc_metric("_reconnects", 1)
                                        pending_req = req
                                        reconnecting_after_break = True
                                    else:
                                        if not req.future.done():
                                            req.future.set_exception(exc)
                                    break
                        finally:
                            self._inc_metric("_active_sessions", -1)
            except asyncio.CancelledError:
                if pending_req is not None and not pending_req.future.done():
                    pending_req.future.set_exception(RuntimeError("MCP 会话池已关闭"))
                raise
            except Exception as exc:
                if reconnecting_after_break:
                    # 旧死连接在 __aexit__ 清理阶段抛出的噪音异常不影响已安排的重连重试。
                    logger.debug(
                        "MCP Worker-%d 清理旧异常会话时忽略残余异常：%s",
                        worker_id,
                        exc,
                    )
                    continue
                # 覆盖建连失败或 initialize 超时等初始化阶段异常。
                logger.warning(
                    "MCP Worker-%d 会话建立或初始化失败：%s",
                    worker_id,
                    exc,
                )
                if pending_req is not None:
                    if pending_req.attempt < self.max_reconnect_attempts:
                        pending_req.attempt += 1
                        self._inc_metric("_reconnects", 1)
                        await asyncio.sleep(0.05)
                    else:
                        if not pending_req.future.done():
                            pending_req.future.set_exception(exc)
                        pending_req = None

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        timeout: float | None = None,
        *,
        _is_warmup: bool = False,
    ) -> dict[str, Any]:
        if name not in TOOLS:
            raise ValueError("不支持的MCP工具")
        self._ensure_started()
        assert self._loop is not None and self._queue is not None

        effective_timeout = float(
            timeout if timeout is not None else self.call_timeout
        )
        if not _is_warmup:
            self._inc_metric("_total_calls", 1)
            logger.info("MCP常驻会话调用 %s", name)

        result_future: Future = Future()
        req = _ToolRequest(
            name=name,
            arguments=arguments,
            timeout=effective_timeout,
            future=result_future,
            is_warmup=_is_warmup,
        )

        self._loop.call_soon_threadsafe(self._queue.put_nowait, req)
        # 外部等待上限包含初始化 + 可能的重连重试开销，避免误把正常慢查询判成假超时。
        wait_limit = (
            effective_timeout * (self.max_reconnect_attempts + 1)
            + self.init_timeout * (self.max_reconnect_attempts + 1)
            + 5.0
        )
        try:
            return result_future.result(timeout=wait_limit)
        except FutureTimeoutError as exc:
            if not _is_warmup:
                self._inc_metric("_failed_calls", 1)
            logger.exception("MCP等待响应超时 tool=%s", name)
            raise ValueError("MCP工具调用超时，请检查后端日志") from exc
        except Exception as exc:
            if not _is_warmup:
                self._inc_metric("_failed_calls", 1)
            logger.exception("MCP调用失败 tool=%s", name)
            raise ValueError("MCP工具调用失败，请检查解释器、配置与后端日志") from exc

    def warmup(self, count: int | None = None) -> list[dict[str, Any]]:
        """预先激活指定数量的常驻会话槽位（默认激活 1 个，最多 pool_size 个）。"""
        self._ensure_started()
        target = self.pool_size if count is None else max(1, min(int(count), self.pool_size))
        results: list[dict[str, Any]] = []
        # 并发发送预热探针，确保不同 Worker 槽位分别完成建连。
        threads: list[threading.Thread] = []
        errors: list[BaseException] = []
        res_lock = threading.Lock()

        def _probe() -> None:
            try:
                res = self.call_tool(
                    "health_check_tool",
                    {},
                    timeout=self.init_timeout,
                    _is_warmup=True,
                )
                with res_lock:
                    results.append(res)
            except BaseException as exc:
                with res_lock:
                    errors.append(exc)

        for _ in range(target):
            t = threading.Thread(target=_probe)
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
        if errors:
            raise errors[0]
        return results

    def health_check(self) -> dict[str, Any]:
        """执行一次真实工具探针并返回会话池健康指标。"""
        probe = self.call_tool("health_check_tool", {}, timeout=self.init_timeout)
        return {"probe": probe, "metrics": self.get_metrics()}

    def get_metrics(self) -> dict[str, Any]:
        with self._metrics_lock:
            total = self._total_calls
            reused = self._reused_calls
            return {
                "running": self._running,
                "pool_size": self.pool_size,
                "active_sessions": self._active_sessions,
                "total_calls": total,
                "reused_calls": reused,
                "cold_starts": self._cold_starts,
                "reconnects": self._reconnects,
                "failed_calls": self._failed_calls,
                "reuse_rate": round(reused / total, 4) if total > 0 else 0.0,
            }

    def shutdown(self, timeout: float = 10.0) -> None:
        """优雅关闭所有常驻 Worker、回收子进程并停止后台事件循环。"""
        with self._lock:
            if not self._running or self._loop is None or self._queue is None:
                return
            loop = self._loop
            queue = self._queue
            workers = list(self._workers)
            thread = self._thread
            self._running = False

        async def _graceful_stop() -> None:
            # 清理尚未执行的排队请求，防止调用线程阻塞。
            while not queue.empty():
                try:
                    pending = queue.get_nowait()
                    if isinstance(pending, _ToolRequest) and not pending.future.done():
                        pending.future.set_exception(RuntimeError("MCP 会话池已关闭"))
                except asyncio.QueueEmpty:
                    break
            for _ in workers:
                await queue.put(_STOP)
            try:
                await asyncio.wait_for(
                    asyncio.gather(*workers, return_exceptions=True),
                    timeout=max(1.0, timeout - 1.0),
                )
            except asyncio.TimeoutError:
                for task in workers:
                    task.cancel()
                await asyncio.gather(*workers, return_exceptions=True)

        try:
            stop_future = asyncio.run_coroutine_threadsafe(_graceful_stop(), loop)
            stop_future.result(timeout=timeout)
        except Exception:
            logger.warning("MCP 会话池优雅停止超时，强制停止事件循环", exc_info=True)
        finally:
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
            if thread is not None and thread.is_alive():
                thread.join(timeout=3.0)
            with self._lock:
                self._loop = None
                self._queue = None
                self._workers = []
                self._thread = None


_default_pool_lock = threading.Lock()
_default_pool: MCPClientPool | None = None


def get_pool() -> MCPClientPool:
    global _default_pool
    with _default_pool_lock:
        if _default_pool is None:
            _default_pool = MCPClientPool()
        return _default_pool


def shutdown(timeout: float = 10.0) -> None:
    """释放全局常驻 MCP 会话池中的所有子进程与线程。"""
    global _default_pool
    with _default_pool_lock:
        pool = _default_pool
        _default_pool = None
    if pool is not None:
        pool.shutdown(timeout=timeout)


def get_metrics() -> dict[str, Any]:
    with _default_pool_lock:
        pool = _default_pool
    if pool is None:
        return {
            "running": False,
            "pool_size": max(1, min(int(settings.MCP_POOL_SIZE), 8)),
            "active_sessions": 0,
            "total_calls": 0,
            "reused_calls": 0,
            "cold_starts": 0,
            "reconnects": 0,
            "failed_calls": 0,
            "reuse_rate": 0.0,
        }
    return pool.get_metrics()


atexit.register(shutdown)


def call_tool(
    name: str,
    arguments: dict[str, Any],
    timeout: float | None = None,
) -> dict[str, Any]:
    if not settings.MCP_ENABLE_POOL:
        return call_tool_oneshot(name, arguments, timeout=timeout)
    return get_pool().call_tool(name, arguments, timeout=timeout)


def query_mysql(question: str):
    data = call_tool("query_mysql_tool", {"question": question})
    # 明确的 SQL 执行失败还原为原异常类型，让图保留统计失败分支。
    if not data["ok"]:
        if data.get("error_type") == "query_execution":
            raise nl2sql_service.QueryExecutionError(data.get("error", "SQL执行失败"))
        raise ValueError(data.get("error", "SQL工具失败"))
    return data["sql"], data["rows"], data["truncated"]


def query_chroma(
    query: str, kind: str, product_ids: list[int] | None = None
):
    data = call_tool(
        "query_chroma_tool", {"query": query, "kind": kind, "product_ids": product_ids}
    )
    if not data["ok"]:
        raise ValueError(data.get("error", "语义工具失败"))
    return data["rows"]


def query_logs(user_id: int, keyword: str = "", limit: int = 5):
    data = call_tool(
        "query_logs_tool", {"user_id": user_id, "keyword": keyword, "limit": limit}
    )
    if not data["ok"]:
        raise ValueError(data.get("error", "日志工具失败"))
    return data["runs"]


def health_check() -> dict[str, Any]:
    return get_pool().health_check()
