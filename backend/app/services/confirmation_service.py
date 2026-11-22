"""人工确认服务：持久化断点核验 + 单次幂等令牌原子消费，保障重启可恢复与高并发 0 重复写入。"""

from __future__ import annotations

import logging
from threading import Lock
from time import perf_counter
from typing import Any

from langgraph.types import Command

from app.agent import graph
from app.agent.checkpointer import ConfirmationTokenStore
from app.common.exceptions import BusinessException
from app.config import CHECKPOINT_DB_PATH, settings
from app.database import SessionLocal
from app.observability import service as obs_service
from app.observability.models import AgentRun

logger = logging.getLogger(__name__)
_store_lock = Lock()
_token_store: ConfirmationTokenStore | None = None


def get_token_store() -> ConfirmationTokenStore:
    global _token_store
    with _store_lock:
        if _token_store is None:
            _token_store = ConfirmationTokenStore(
                CHECKPOINT_DB_PATH,
                ttl_seconds=settings.CONFIRM_TOKEN_TTL_SECONDS,
            )
        return _token_store


def close_token_store() -> None:
    global _token_store
    with _store_lock:
        store = _token_store
        _token_store = None
    if store is not None:
        store.close()


def _checkpoint_state(thread_id: str, analysis_graph=None):
    """读取当前线程的检查点；存储异常时返回 None，不向接口抛 500。"""
    config = {"configurable": {"thread_id": thread_id}}
    target_graph = analysis_graph or graph.get_analysis_graph()
    try:
        return config, target_graph.get_state(config)
    except Exception:
        logger.exception("读取检查点失败：%s", thread_id)
        return config, None


def get_pending_confirmation(
    thread_id: str,
    user_id: int,
    *,
    analysis_graph=None,
    token_store: ConfirmationTokenStore | None = None,
) -> dict[str, Any] | None:
    _, snap = _checkpoint_state(thread_id, analysis_graph=analysis_graph)
    # 检查点不存在、已结束或未停在确认节点时，没有可操作的计划。
    if snap is None or snap.next != ("confirm_gate",):
        return None
    # thread_id 只是定位标识，不能代替用户身份；不向其他用户暴露计划。
    if snap.values.get("user_id") != user_id:
        return None

    store = token_store or get_token_store()
    confirm_token = store.issue_or_get(thread_id, user_id)
    if confirm_token is None:
        # 已被并发抢占处理中或消费完毕，不再暴露可操作计划。
        return None

    values = snap.values
    try:
        return {
            "thread_id": thread_id,
            "confirm_token": confirm_token,
            "actions": values["pending_actions"],
            "risk_level": values["risk_level"],
            "reason": values["decide_reason"],
        }
    except KeyError:
        # 旧检查点或损坏状态没有完整计划，不能显示可操作的确认按钮。
        logger.warning("确认检查点缺少计划字段：%s", thread_id)
        return None


def resume_actions(
    thread_id: str,
    approved: bool,
    user_id: int,
    confirm_token: str | None = None,
    *,
    analysis_graph=None,
    token_store: ConfirmationTokenStore | None = None,
    sync_observability: bool = True,
) -> dict[str, Any]:
    """原子校验归属与单次幂等令牌，唯一抢占后恢复图检查点并落库业务动作。"""
    target_graph = analysis_graph or graph.get_analysis_graph()
    store = token_store or get_token_store()

    config, snap = _checkpoint_state(thread_id, analysis_graph=target_graph)
    if snap is None or snap.next != ("confirm_gate",):
        raise BusinessException("没有待确认的任务，或检查点已失效", code=409)
    if snap.values.get("user_id") != user_id:
        raise BusinessException("无权确认该任务", code=403)

    # 通过持久化 SQLite BEGIN IMMEDIATE 原子状态机抢占执行权（pending -> processing）。
    acquired, reason = store.acquire(thread_id, user_id, token=confirm_token)
    if not acquired:
        if reason == "forbidden":
            raise BusinessException("无权确认该任务", code=403)
        if reason == "invalid_token":
            raise BusinessException("确认令牌无效或已过期，请刷新后重试", code=409)
        raise BusinessException("该确认计划正在处理或已完成，请勿重复提交", code=409)

    run_id = snap.values.get("run_id")
    previous_ms = 0
    if sync_observability and run_id:
        with SessionLocal() as db:
            run = db.get(AgentRun, run_id)
            previous_ms = (run.elapsed_ms or 0) if run else 0

    started = perf_counter()
    try:
        # Command 将选择送回原 interrupt 调用；不重新查询，也不重新规划。
        target_graph.invoke(Command(resume={"approved": approved}), config=config)
    except Exception:
        # 若图仍在 confirm_gate（未推进），回滚令牌回 pending 保留可重试性；否则标记 failed。
        _, latest = _checkpoint_state(thread_id, analysis_graph=target_graph)
        if latest is not None and latest.next == ("confirm_gate",):
            store.finalize(thread_id, "pending")
        else:
            store.finalize(thread_id, "failed")
        if sync_observability and run_id:
            obs_service.finish_run(
                run_id,
                "error",
                error_message="动作执行失败",
                elapsed_ms=previous_ms + int((perf_counter() - started) * 1000),
            )
        raise

    final = target_graph.get_state(config).values
    final_status = "consumed" if final.get("human_approved") else "cancelled"
    store.finalize(thread_id, final_status)

    if sync_observability and final.get("run_id"):
        obs_status = "success" if final["human_approved"] else "cancelled"
        # 人工等待时间不计入执行耗时；增加的是本次恢复处理的时间。
        obs_service.finish_run(
            final["run_id"],
            obs_status,
            elapsed_ms=previous_ms + int((perf_counter() - started) * 1000),
        )
    return {
        "thread_id": thread_id,
        "approved": final["human_approved"],
        "status_message": final["status_message"],
        "actions_executed": final.get("actions_executed", []),
    }
