"""第三步自动化测试：SQLite 持久化 Checkpointer 重启恢复、单次幂等令牌并发防重入、TTL+LRU 缓存。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
from threading import Barrier, Lock
import time
from typing import Any
import unittest
from unittest.mock import MagicMock, patch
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
from app.services import confirmation_service, embedding_service, query_router_service
from app.utils.cache import TTLLRUCache


def _build_confirm_test_graph(checkpointer, executed_log: list[str], delay_s: float = 0.0):
    """构建最小闭环测试图：plan -> confirm_gate(interrupt) -> execute_actions。"""
    exec_lock = Lock()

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
        decision = interrupt(
            {
                "message": "请确认是否执行以下动作",
                "risk_level": state["risk_level"],
                "reason": state["decide_reason"],
                "actions": state["pending_actions"],
            }
        )
        approved = isinstance(decision, dict) and decision.get("approved") is True
        return {
            "human_approved": approved,
            "status_message": "计划已确认" if approved else "用户已取消，跳过动作",
        }

    def node_execute(state: AgentState) -> dict[str, Any]:
        if not state.get("human_approved"):
            return {"actions_executed": [], "status_message": "未执行动作"}
        if delay_s > 0:
            time.sleep(delay_s)
        with exec_lock:
            executed_log.append(f"executed:{state.get('question')}")
        return {
            "actions_executed": [{"type": "send_alert", "ok": True, "alert_id": 101}],
            "status_message": "已执行 1 个动作",
        }

    builder = StateGraph(AgentState)
    builder.add_node("plan", node_plan)
    builder.add_node("confirm_gate", node_confirm)
    builder.add_node("execute_actions", node_execute)
    builder.add_edge(START, "plan")
    builder.add_edge("plan", "confirm_gate")
    builder.add_edge("confirm_gate", "execute_actions")
    builder.add_edge("execute_actions", END)
    return builder.compile(checkpointer=checkpointer)


class TestPersistenceAndCache(unittest.TestCase):
    def test_sqlite_checkpoint_survives_simulated_restart_vs_inmemory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "checkpoints.sqlite3"
            thread_id = uuid4().hex

            # 1. SQLite 持久化版本：执行至 interrupt 后彻底销毁图和连接模拟进程重启。
            log1: list[str] = []
            saver1 = SQLiteCheckpointSaver(db_path)
            g1 = _build_confirm_test_graph(saver1, log1)
            g1.invoke(
                {"question": "轻云运动跑鞋差评分析", "user_id": 1},
                config={"configurable": {"thread_id": thread_id}},
            )
            saver1.close()

            # 模拟服务重启：使用全新的 SQLiteCheckpointSaver、TokenStore 与图实例读取原 thread_id。
            log2: list[str] = []
            saver2 = SQLiteCheckpointSaver(db_path)
            store2 = ConfirmationTokenStore(db_path)
            try:
                g2 = _build_confirm_test_graph(saver2, log2)
                pending = confirmation_service.get_pending_confirmation(
                    thread_id, 1, analysis_graph=g2, token_store=store2
                )
                self.assertIsNotNone(pending)
                self.assertEqual(pending["thread_id"], thread_id)
                self.assertEqual(len(pending["confirm_token"]), 32)

                res = confirmation_service.resume_actions(
                    thread_id,
                    True,
                    1,
                    confirm_token=pending["confirm_token"],
                    analysis_graph=g2,
                    token_store=store2,
                    sync_observability=False,
                )
                self.assertTrue(res["approved"])
                self.assertEqual(len(log2), 1)

                # 令牌消费后再次提交必须 409 拒绝。
                with self.assertRaises(BusinessException) as ctx:
                    confirmation_service.resume_actions(
                        thread_id,
                        True,
                        1,
                        confirm_token=pending["confirm_token"],
                        analysis_graph=g2,
                        token_store=store2,
                        sync_observability=False,
                    )
                self.assertEqual(ctx.exception.code, 409)
            finally:
                store2.close()
                saver2.close()

            # 2. 对照 InMemorySaver：重启重建新实例后断点彻底丢失。
            mem_thread = uuid4().hex
            g_mem1 = _build_confirm_test_graph(InMemorySaver(), [])
            g_mem1.invoke(
                {"question": "测试内存断点", "user_id": 1},
                config={"configurable": {"thread_id": mem_thread}},
            )
            g_mem2 = _build_confirm_test_graph(InMemorySaver(), [])
            snap = g_mem2.get_state({"configurable": {"thread_id": mem_thread}})
            self.assertEqual(snap.next, ())

    def test_high_concurrency_confirm_idempotency_zero_duplicate_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "concurrent.sqlite3"
            thread_id = uuid4().hex
            executed_log: list[str] = []

            saver = SQLiteCheckpointSaver(db_path)
            store = ConfirmationTokenStore(db_path)
            try:
                g = _build_confirm_test_graph(saver, executed_log, delay_s=0.03)
                g.invoke(
                    {"question": "高并发重复确认测试", "user_id": 7},
                    config={"configurable": {"thread_id": thread_id}},
                )
                pending = confirmation_service.get_pending_confirmation(
                    thread_id, 7, analysis_graph=g, token_store=store
                )
                assert pending is not None
                token = pending["confirm_token"]

                workers = 20
                barrier = Barrier(workers)

                def _attempt() -> tuple[str, Any]:
                    barrier.wait()
                    try:
                        data = confirmation_service.resume_actions(
                            thread_id,
                            True,
                            7,
                            confirm_token=token,
                            analysis_graph=g,
                            token_store=store,
                            sync_observability=False,
                        )
                        return ("ok", data)
                    except BusinessException as exc:
                        return ("rejected", exc.code)

                with ThreadPoolExecutor(max_workers=workers) as executor:
                    outcomes = list(executor.map(lambda _: _attempt(), range(workers)))

                ok_count = sum(1 for status, _ in outcomes if status == "ok")
                rejected_409 = sum(
                    1 for status, code in outcomes if status == "rejected" and code == 409
                )
                self.assertEqual(ok_count, 1, f"高并发下必须恰好成功 1 次，实际：{outcomes}")
                self.assertEqual(rejected_409, workers - 1)
                self.assertEqual(len(executed_log), 1, "业务动作不得重复写入！")
            finally:
                store.close()
                saver.close()

    def test_token_security_and_cross_user_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "security.sqlite3"
            thread_id = uuid4().hex
            executed_log: list[str] = []
            saver = SQLiteCheckpointSaver(db_path)
            store = ConfirmationTokenStore(db_path)
            try:
                g = _build_confirm_test_graph(saver, executed_log)
                g.invoke(
                    {"question": "权限隔离测试", "user_id": 1},
                    config={"configurable": {"thread_id": thread_id}},
                )
                # 其他用户不可读取待确认计划
                self.assertIsNone(
                    confirmation_service.get_pending_confirmation(
                        thread_id, 2, analysis_graph=g, token_store=store
                    )
                )
                pending = confirmation_service.get_pending_confirmation(
                    thread_id, 1, analysis_graph=g, token_store=store
                )
                assert pending is not None

                # 其他用户尝试确认 -> 403
                with self.assertRaises(BusinessException) as ctx_403:
                    confirmation_service.resume_actions(
                        thread_id,
                        True,
                        2,
                        confirm_token=pending["confirm_token"],
                        analysis_graph=g,
                        token_store=store,
                        sync_observability=False,
                    )
                self.assertEqual(ctx_403.exception.code, 403)

                # 伪造错误令牌 -> 409 且不消费原令牌
                with self.assertRaises(BusinessException) as ctx_bad:
                    confirmation_service.resume_actions(
                        thread_id,
                        True,
                        1,
                        confirm_token="0" * 32,
                        analysis_graph=g,
                        token_store=store,
                        sync_observability=False,
                    )
                self.assertEqual(ctx_bad.exception.code, 409)

                # 正确令牌随后仍可正常取消
                res = confirmation_service.resume_actions(
                    thread_id,
                    False,
                    1,
                    confirm_token=pending["confirm_token"],
                    analysis_graph=g,
                    token_store=store,
                    sync_observability=False,
                )
                self.assertFalse(res["approved"])
                self.assertEqual(executed_log, [])
            finally:
                store.close()
                saver.close()

    def test_ttl_lru_cache_eviction_and_expiry(self) -> None:
        cache: TTLLRUCache[int] = TTLLRUCache(name="test", max_size=2, ttl_seconds=0.15)
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertEqual(cache.get("a"), (True, 1))  # 刷新 a 为最近使用
        cache.set("c", 3)  # 应淘汰 b
        self.assertEqual(cache.get("b"), (False, None))
        self.assertEqual(cache.get("a"), (True, 1))
        self.assertEqual(cache.get("c"), (True, 3))
        time.sleep(0.2)
        self.assertEqual(cache.get("a"), (False, None))
        stats = cache.get_stats()
        self.assertEqual(stats["evictions"], 1)
        self.assertGreater(stats["hit_rate"], 0.0)

    def test_embedding_cache_partial_batch_hit_and_dedup(self) -> None:
        embedding_service.clear_embedding_cache()
        api_calls: list[list[str]] = []

        def _fake_create(*, model, input, encoding_format):
            api_calls.append(list(input))
            items = []
            for idx, text in enumerate(input):
                item = MagicMock()
                item.index = idx
                item.embedding = [float(len(text)), float(idx + 1)]
                items.append(item)
            resp = MagicMock()
            resp.data = items
            return resp

        fake_client = MagicMock()
        fake_client.__enter__.return_value = fake_client
        fake_client.embeddings.create.side_effect = _fake_create

        with patch("app.services.embedding_service.OpenAI", return_value=fake_client):
            v1 = embedding_service.embed_texts(["开胶", "缩水", "毛刺"])
            self.assertEqual(len(v1), 3)
            self.assertEqual(len(api_calls), 1)
            self.assertEqual(api_calls[0], ["开胶", "缩水", "毛刺"])

            # 二次查询含 2 个命中 + 1 个新词重复 2 次 -> 远端只应发 1 条 ["异味"]！
            v2 = embedding_service.embed_texts(["缩水", "异味", "开胶", "异味"])
            self.assertEqual(len(v2), 4)
            self.assertEqual(len(api_calls), 2)
            self.assertEqual(api_calls[1], ["异味"])
            self.assertEqual(v2[0], v1[1])
            self.assertEqual(v2[2], v1[0])
            self.assertEqual(v2[1], v2[3])

        stats = embedding_service.get_embedding_cache_stats()
        self.assertEqual(stats["hits"], 2)
        self.assertEqual(stats["misses"], 5)
        embedding_service.clear_embedding_cache()

    def test_product_names_cache_reduces_db_queries(self) -> None:
        query_router_service.invalidate_product_names_cache()
        query_router_service._product_names_cache.reset_stats()

        db_hits = 0

        class _FakeResult:
            def scalars(self):
                return ["轻云运动跑鞋", "保温杯 500ml", "洗衣液 2L"]

        class _FakeSession:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, stmt):
                nonlocal db_hits
                db_hits += 1
                return _FakeResult()

        with (
            patch.object(query_router_service, "query_engine", object()),
            patch.object(query_router_service, "QuerySessionLocal", _FakeSession),
        ):
            for _ in range(10):
                names = query_router_service.load_product_names()
                self.assertEqual(len(names), 3)
            self.assertEqual(db_hits, 1)
            stats = query_router_service.get_product_names_cache_stats()
            self.assertEqual(stats["hits"], 9)
            self.assertEqual(stats["misses"], 1)
            self.assertAlmostEqual(stats["hit_rate"], 0.9)

            # 手动失效后重新查库
            query_router_service.invalidate_product_names_cache()
            query_router_service.load_product_names()
            self.assertEqual(db_hits, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
