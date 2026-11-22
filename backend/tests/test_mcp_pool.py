"""MCP 常驻会话池自动化测试：验证会话复用、子进程崩溃自动重连、业务错隔离与并发安全。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import signal
import sys
import time
import unittest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.mcp_client.client import MCPClientPool


def _kill_pid(pid: int) -> None:
    """跨平台强制结束测试中的 MCP 子进程，模拟进程意外崩溃。"""
    # Windows 下 os.kill(pid, SIGTERM) 直接调用 TerminateProcess，不依赖外部命令。
    sig = signal.SIGTERM if os.name == "nt" else signal.SIGKILL
    os.kill(pid, sig)


def _pid_exists(pid: int) -> bool:
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == STILL_ACTIVE
            return False
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class TestMCPClientPool(unittest.TestCase):
    def test_session_reuse_same_pid(self) -> None:
        pool = MCPClientPool(pool_size=1, init_timeout=30.0, call_timeout=30.0)
        try:
            pids = [
                pool.call_tool("health_check_tool", {})["pid"] for _ in range(5)
            ]
            self.assertEqual(len(set(pids)), 1, f"期望复用同一子进程 PID，实际：{pids}")
            metrics = pool.get_metrics()
            self.assertEqual(metrics["cold_starts"], 1)
            self.assertEqual(metrics["total_calls"], 5)
            self.assertEqual(metrics["reused_calls"], 4)
            self.assertEqual(metrics["reconnects"], 0)
            self.assertAlmostEqual(metrics["reuse_rate"], 0.8)
        finally:
            pool.shutdown()

    def test_auto_reconnect_after_server_crash(self) -> None:
        pool = MCPClientPool(
            pool_size=1,
            init_timeout=30.0,
            call_timeout=15.0,
            max_reconnect_attempts=1,
        )
        try:
            first = pool.call_tool("health_check_tool", {})
            old_pid = first["pid"]

            # 强制杀死常驻 MCP 子进程，模拟服务异常崩溃。
            _kill_pid(old_pid)
            time.sleep(0.3)

            # 下一次调用应自动识别断连、拉起新子进程并重试成功。
            recovered = pool.call_tool("health_check_tool", {})
            new_pid = recovered["pid"]
            self.assertTrue(recovered["ok"])
            self.assertNotEqual(old_pid, new_pid)

            # 恢复后再次调用应持续复用新子进程。
            follow = pool.call_tool("health_check_tool", {})
            self.assertEqual(follow["pid"], new_pid)

            metrics = pool.get_metrics()
            self.assertGreaterEqual(metrics["reconnects"], 1)
            self.assertGreaterEqual(metrics["cold_starts"], 2)
            self.assertEqual(metrics["failed_calls"], 0)
        finally:
            pool.shutdown()

    def test_business_error_does_not_reset_healthy_session(self) -> None:
        pool = MCPClientPool(pool_size=1, init_timeout=30.0, call_timeout=15.0)
        try:
            pid_before = pool.call_tool("health_check_tool", {})["pid"]

            # query_chroma_tool 空查询触发服务端校验错误（isError=True），不应销毁健康会话。
            with self.assertRaises(ValueError):
                pool.call_tool("query_chroma_tool", {"query": "   ", "kind": "review"})

            pid_after = pool.call_tool("health_check_tool", {})["pid"]
            self.assertEqual(pid_before, pid_after)
            metrics = pool.get_metrics()
            self.assertEqual(metrics["reconnects"], 0)
            self.assertEqual(metrics["cold_starts"], 1)
            self.assertEqual(metrics["failed_calls"], 1)
        finally:
            pool.shutdown()

    def test_concurrent_pool_calls_and_shutdown(self) -> None:
        pool = MCPClientPool(pool_size=2, init_timeout=30.0, call_timeout=30.0)
        pids_seen: set[int] = set()
        try:
            pool.warmup(2)
            with ThreadPoolExecutor(max_workers=6) as executor:
                futures = [
                    executor.submit(pool.call_tool, "health_check_tool", {})
                    for _ in range(16)
                ]
                results = [f.result() for f in futures]
            self.assertEqual(len(results), 16)
            self.assertTrue(all(item["ok"] for item in results))
            pids_seen = {item["pid"] for item in results}
            self.assertLessEqual(len(pids_seen), 2)

            metrics = pool.get_metrics()
            self.assertEqual(metrics["total_calls"], 16)
            self.assertEqual(metrics["reused_calls"], 16)
            self.assertEqual(metrics["failed_calls"], 0)
        finally:
            pool.shutdown()

        # 验证优雅关闭后状态清零且子进程已被回收。
        metrics_after = pool.get_metrics()
        self.assertFalse(metrics_after["running"])
        self.assertEqual(metrics_after["active_sessions"], 0)
        time.sleep(0.3)
        for pid in pids_seen:
            self.assertFalse(_pid_exists(pid), f"关闭后子进程 PID={pid} 仍残留")

    def test_unsupported_tool_rejected_without_spawning(self) -> None:
        pool = MCPClientPool(pool_size=1)
        try:
            with self.assertRaises(ValueError):
                pool.call_tool("drop_database_tool", {})
            metrics = pool.get_metrics()
            self.assertEqual(metrics["cold_starts"], 0)
            self.assertFalse(metrics["running"])
        finally:
            pool.shutdown()


if __name__ == "__main__":
    unittest.main(verbosity=2)
